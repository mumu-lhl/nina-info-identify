const std = @import("std");

const alloc = std.heap.c_allocator;

/// C ABI result holding a canonical sorted CSR matrix with float32 counts.
pub const NinaCsrResult = extern struct {
    indptr: ?[*]i64,
    indices: ?[*]i32,
    values: ?[*]f32,
    nnz: u64,
    num_docs: u64,
    n_features: u64,
    indptr_cap: u64,
    data_cap: u64,
};

const CHAR_SEED: u64 = 0x517cc1b727220a95;
const WORD_SEED: u64 = 0x9e3779b97f4a7c15;

pub export fn nina_version() u32 {
    return 1;
}

/// Fast UTF-8 byte-length lookup for the leading byte. Invalid bytes advance by 1.
inline fn utf8Step(b: u8) usize {
    if (b < 0x80) return 1;
    if ((b & 0xE0) == 0xC0) return 2;
    if ((b & 0xF0) == 0xE0) return 3;
    if ((b & 0xF8) == 0xF0) return 4;
    return 1;
}

inline fn isAsciiWordByte(b: u8) bool {
    return (b >= 'a' and b <= 'z') or
        (b >= 'A' and b <= 'Z') or
        (b >= '0' and b <= '9') or
        b == '_';
}

inline fn isWordStart(bytes: []const u8, pos: usize) bool {
    const b = bytes[pos];
    if (b < 0x80) return isAsciiWordByte(b);
    // Treat multi-byte UTF-8 letters/ideographs outside common CJK punctuation as word bytes.
    if (b == 0xE3 and pos + 2 < bytes.len and bytes[pos + 1] == 0x80) return false;
    if (b == 0xEF and pos + 2 < bytes.len and (bytes[pos + 1] == 0xBC or bytes[pos + 1] == 0xBD)) {
        return false;
    }
    if (b == 0xE2 and pos + 2 < bytes.len and bytes[pos + 1] == 0x80) return false;
    return true;
}

const TokenSpan = struct {
    start: u32,
    end: u32,
};

const WorkerArgs = struct {
    data: []const u8,
    offsets: []const u64,
    doc_start: usize,
    doc_end: usize,
    char_min: usize,
    char_max: usize,
    char_features: u64,
    word_min: usize,
    word_max: usize,
    word_features: u64,
    max_chars: usize,
    // Outputs per worker chunk:
    counts: []u64, // length = doc_end - doc_start
    indices: std.ArrayList(i32) = .empty,
    values: std.ArrayList(f32) = .empty,
    failed: bool = false,
};

fn processRange(args: *WorkerArgs) void {
    var cp_offsets: std.ArrayList(u32) = .empty;
    defer cp_offsets.deinit(alloc);

    var word_spans: std.ArrayList(TokenSpan) = .empty;
    defer word_spans.deinit(alloc);

    var raw_hits: std.ArrayList(i32) = .empty;
    defer raw_hits.deinit(alloc);

    const char_off: i32 = @intCast(args.char_features);
    const has_char = args.char_features > 0 and args.char_max > 0 and args.char_min <= args.char_max;
    const has_word = args.word_features > 0 and args.word_max > 0 and args.word_min <= args.word_max;

    const char_mask_pow2 = has_char and (args.char_features & (args.char_features - 1)) == 0;
    const word_mask_pow2 = has_word and (args.word_features & (args.word_features - 1)) == 0;
    const char_mask = args.char_features -| 1;
    const word_mask = args.word_features -| 1;

    var d = args.doc_start;
    while (d < args.doc_end) : (d += 1) {
        const b_start: usize = @intCast(args.offsets[d]);
        const b_end: usize = @intCast(args.offsets[d + 1]);
        if (b_end < b_start or b_end > args.data.len) {
            args.failed = true;
            return;
        }
        const doc = args.data[b_start..b_end];

        cp_offsets.clearRetainingCapacity();
        word_spans.clearRetainingCapacity();
        raw_hits.clearRetainingCapacity();

        // Single pass: collect UTF-8 codepoint boundaries up to max_chars.
        var pos: usize = 0;
        var cp_count: usize = 0;
        cp_offsets.append(alloc, 0) catch {
            args.failed = true;
            return;
        };
        while (pos < doc.len) {
            if (args.max_chars > 0 and cp_count >= args.max_chars) break;
            const step = utf8Step(doc[pos]);
            const next = if (pos + step <= doc.len) pos + step else doc.len;
            pos = next;
            cp_count += 1;
            cp_offsets.append(alloc, @intCast(pos)) catch {
                args.failed = true;
                return;
            };
        }
        const clipped_doc = doc[0..pos];

        // 1) Character n-grams over exact UTF-8 codepoint boundaries.
        if (has_char and cp_count >= args.char_min) {
            const max_n = @min(args.char_max, cp_count);
            var n = args.char_min;
            while (n <= max_n) : (n += 1) {
                const limit = cp_count - n + 1;
                var i: usize = 0;
                while (i < limit) : (i += 1) {
                    const s = cp_offsets.items[i];
                    const e = cp_offsets.items[i + n];
                    const h = std.hash.Wyhash.hash(CHAR_SEED, clipped_doc[s..e]);
                    const bucket: u64 = if (char_mask_pow2) (h & char_mask) else (h % args.char_features);
                    raw_hits.append(alloc, @intCast(bucket)) catch {
                        args.failed = true;
                        return;
                    };
                }
            }
        }

        // 2) Word n-grams over contiguous ASCII word / non-punct UTF-8 tokens.
        if (has_word and clipped_doc.len > 0) {
            var wp: usize = 0;
            while (wp < clipped_doc.len) {
                while (wp < clipped_doc.len and !isWordStart(clipped_doc, wp)) {
                    const step = utf8Step(clipped_doc[wp]);
                    wp = if (wp + step <= clipped_doc.len) wp + step else clipped_doc.len;
                }
                const tok_start = wp;
                while (wp < clipped_doc.len and isWordStart(clipped_doc, wp)) {
                    const step = utf8Step(clipped_doc[wp]);
                    wp = if (wp + step <= clipped_doc.len) wp + step else clipped_doc.len;
                }
                if (wp > tok_start) {
                    word_spans.append(alloc, .{
                        .start = @intCast(tok_start),
                        .end = @intCast(wp),
                    }) catch {
                        args.failed = true;
                        return;
                    };
                }
            }

            const wcount = word_spans.items.len;
            if (wcount >= args.word_min) {
                const max_wn = @min(args.word_max, wcount);
                var n = args.word_min;
                while (n <= max_wn) : (n += 1) {
                    const limit = wcount - n + 1;
                    var i: usize = 0;
                    while (i < limit) : (i += 1) {
                        var hasher = std.hash.Wyhash.init(WORD_SEED);
                        var k: usize = 0;
                        while (k < n) : (k += 1) {
                            if (k > 0) hasher.update(" ");
                            const sp = word_spans.items[i + k];
                            hasher.update(clipped_doc[sp.start..sp.end]);
                        }
                        const h = hasher.final();
                        const bucket: u64 = if (word_mask_pow2) (h & word_mask) else (h % args.word_features);
                        raw_hits.append(alloc, char_off + @as(i32, @intCast(bucket))) catch {
                            args.failed = true;
                            return;
                        };
                    }
                }
            }
        }

        // Sort + run-length encode -> canonical sorted CSR row with exact counts.
        const hits = raw_hits.items;
        if (hits.len == 0) {
            args.counts[d - args.doc_start] = 0;
            continue;
        }
        std.mem.sort(i32, hits, {}, std.sort.asc(i32));

        var unique_count: u64 = 0;
        var idx_i: usize = 0;
        while (idx_i < hits.len) {
            const fid = hits[idx_i];
            var cnt: u32 = 1;
            idx_i += 1;
            while (idx_i < hits.len and hits[idx_i] == fid) : (idx_i += 1) {
                cnt += 1;
            }
            args.indices.append(alloc, fid) catch {
                args.failed = true;
                return;
            };
            args.values.append(alloc, @floatFromInt(cnt)) catch {
                args.failed = true;
                return;
            };
            unique_count += 1;
        }
        args.counts[d - args.doc_start] = unique_count;
    }
}

/// Free arrays allocated by `nina_hash_batch`.
pub export fn nina_free_csr(res: ?*NinaCsrResult) void {
    const r = res orelse return;
    if (r.indptr) |p| {
        const cap: usize = @intCast(r.indptr_cap);
        alloc.free(p[0..cap]);
        r.indptr = null;
    }
    if (r.indices) |p| {
        const cap: usize = @intCast(r.data_cap);
        alloc.free(p[0..cap]);
        r.indices = null;
    }
    if (r.values) |p| {
        const cap: usize = @intCast(r.data_cap);
        alloc.free(p[0..cap]);
        r.values = null;
    }
    r.nnz = 0;
    r.indptr_cap = 0;
    r.data_cap = 0;
}

/// Hash a batch of UTF-8 documents into a canonical CSR count matrix.
/// Returns 0 on success, non-zero on error.
pub export fn nina_hash_batch(
    data_ptr: ?[*]const u8,
    data_len: usize,
    offsets_ptr: ?[*]const u64,
    num_docs: usize,
    char_min: u32,
    char_max: u32,
    char_features: u32,
    word_min: u32,
    word_max: u32,
    word_features: u32,
    max_chars: u32,
    num_threads: u32,
    out_res: ?*NinaCsrResult,
) c_int {
    const out = out_res orelse return 1;
    out.* = .{
        .indptr = null,
        .indices = null,
        .values = null,
        .nnz = 0,
        .num_docs = @intCast(num_docs),
        .n_features = @as(u64, char_features) + @as(u64, word_features),
        .indptr_cap = 0,
        .data_cap = 0,
    };

    const total_features: u64 = @as(u64, char_features) + @as(u64, word_features);
    if (total_features > std.math.maxInt(i32)) return 2;

    if (num_docs == 0) {
        const indptr = alloc.alloc(i64, 1) catch return 3;
        indptr[0] = 0;
        out.indptr = indptr.ptr;
        out.indptr_cap = 1;
        return 0;
    }

    const off_ptr = offsets_ptr orelse return 4;
    const offsets = off_ptr[0 .. num_docs + 1];
    const data: []const u8 = if (data_len == 0)
        &[_]u8{}
    else if (data_ptr) |p|
        p[0..data_len]
    else
        return 5;

    const auto_threads: usize = std.Thread.getCpuCount() catch 1;
    var n_workers: usize = if (num_threads == 0) auto_threads else @intCast(num_threads);
    if (n_workers < 1) n_workers = 1;
    if (n_workers > 64) n_workers = 64;
    if (num_docs < 512) n_workers = 1;
    if (n_workers > num_docs) n_workers = num_docs;

    const doc_counts = alloc.alloc(u64, num_docs) catch return 6;
    defer alloc.free(doc_counts);

    const workers = alloc.alloc(WorkerArgs, n_workers) catch return 7;
    defer {
        for (workers) |*w| {
            w.indices.deinit(alloc);
            w.values.deinit(alloc);
        }
        alloc.free(workers);
    }

    const chunk = (num_docs + n_workers - 1) / n_workers;
    for (workers, 0..) |*w, wi| {
        const ds = @min(wi * chunk, num_docs);
        const de = @min(ds + chunk, num_docs);
        w.* = .{
            .data = data,
            .offsets = offsets,
            .doc_start = ds,
            .doc_end = de,
            .char_min = @intCast(char_min),
            .char_max = @intCast(char_max),
            .char_features = @intCast(char_features),
            .word_min = @intCast(word_min),
            .word_max = @intCast(word_max),
            .word_features = @intCast(word_features),
            .max_chars = @intCast(max_chars),
            .counts = doc_counts[ds..de],
        };
    }

    if (n_workers == 1) {
        processRange(&workers[0]);
    } else {
        var threads: [63]std.Thread = undefined;
        var spawned: usize = 0;
        for (workers[1..]) |*w| {
            threads[spawned] = std.Thread.spawn(.{}, processRange, .{w}) catch {
                // Fall back inline on spawn failure.
                processRange(w);
                continue;
            };
            spawned += 1;
        }
        processRange(&workers[0]);
        for (threads[0..spawned]) |t| {
            t.join();
        }
    }

    for (workers) |w| {
        if (w.failed) return 9;
    }

    // Build prefix-sum indptr and merge worker chunks into contiguous buffers.
    const indptr = alloc.alloc(i64, num_docs + 1) catch return 10;
    indptr[0] = 0;
    var total_nnz: u64 = 0;
    for (doc_counts, 0..) |c, i| {
        total_nnz += c;
        indptr[i + 1] = @intCast(total_nnz);
    }

    const total_nnz_usize: usize = @intCast(total_nnz);
    if (total_nnz_usize == 0) {
        out.indptr = indptr.ptr;
        out.indptr_cap = @intCast(num_docs + 1);
        out.nnz = 0;
        return 0;
    }

    const indices = alloc.alloc(i32, total_nnz_usize) catch {
        alloc.free(indptr);
        return 11;
    };
    const values = alloc.alloc(f32, total_nnz_usize) catch {
        alloc.free(indptr);
        alloc.free(indices);
        return 12;
    };

    var cursor: usize = 0;
    for (workers) |w| {
        const len = w.indices.items.len;
        @memcpy(indices[cursor .. cursor + len], w.indices.items);
        @memcpy(values[cursor .. cursor + len], w.values.items);
        cursor += len;
    }

    out.indptr = indptr.ptr;
    out.indices = indices.ptr;
    out.values = values.ptr;
    out.nnz = total_nnz;
    out.num_docs = @intCast(num_docs);
    out.n_features = total_features;
    out.indptr_cap = @intCast(num_docs + 1);
    out.data_cap = total_nnz;
    return 0;
}
