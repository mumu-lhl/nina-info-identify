const std = @import("std");
const common = @import("common.zig");
const alloc = common.alloc;

const HashWorkerArgs = struct {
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
    counts: []u64,
    indices: std.ArrayList(i32) = .empty,
    values: std.ArrayList(f32) = .empty,
    failed: bool = false,
};

fn processHashRange(args: *HashWorkerArgs) void {
    var scratch: common.DocScratch = .{};
    defer scratch.deinit();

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
        scratch.hits32.clearRetainingCapacity();
        const cp = common.collectCodepoints(args.data[b_start..b_end], args.max_chars, &scratch.cp_offsets) orelse {
            args.failed = true;
            return;
        };

        if (has_char and cp.cp_count >= args.char_min) {
            const max_n = @min(args.char_max, cp.cp_count);
            var n = args.char_min;
            while (n <= max_n) : (n += 1) {
                const limit = cp.cp_count - n + 1;
                var i: usize = 0;
                while (i < limit) : (i += 1) {
                    const s = scratch.cp_offsets.items[i];
                    const e = scratch.cp_offsets.items[i + n];
                    const h = std.hash.Wyhash.hash(common.CHAR_SEED, cp.clipped[s..e]);
                    const bucket: u64 = if (char_mask_pow2) (h & char_mask) else (h % args.char_features);
                    scratch.hits32.append(alloc, @intCast(bucket)) catch {
                        args.failed = true;
                        return;
                    };
                }
            }
        }

        if (has_word and cp.clipped.len > 0) {
            if (!common.collectWordSpans(cp.clipped, &scratch.word_spans)) {
                args.failed = true;
                return;
            }
            const wcount = scratch.word_spans.items.len;
            if (wcount >= args.word_min) {
                const max_wn = @min(args.word_max, wcount);
                var n = args.word_min;
                while (n <= max_wn) : (n += 1) {
                    const limit = wcount - n + 1;
                    var i: usize = 0;
                    while (i < limit) : (i += 1) {
                        var hasher = std.hash.Wyhash.init(common.WORD_SEED);
                        var k: usize = 0;
                        while (k < n) : (k += 1) {
                            if (k > 0) hasher.update(" ");
                            const sp = scratch.word_spans.items[i + k];
                            hasher.update(cp.clipped[sp.start..sp.end]);
                        }
                        const h = hasher.final();
                        const bucket: u64 = if (word_mask_pow2) (h & word_mask) else (h % args.word_features);
                        scratch.hits32.append(alloc, char_off + @as(i32, @intCast(bucket))) catch {
                            args.failed = true;
                            return;
                        };
                    }
                }
            }
        }

        const hits = scratch.hits32.items;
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

pub fn hashBatch(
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
    out_res: ?*common.NinaCsrResult,
) c_int {
    const out = out_res orelse return 1;
    const total_features: u64 = @as(u64, char_features) + @as(u64, word_features);
    out.* = .{
        .indptr = null,
        .indices = null,
        .values = null,
        .nnz = 0,
        .num_docs = @intCast(num_docs),
        .n_features = total_features,
        .indptr_cap = 0,
        .data_cap = 0,
    };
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
    const data: []const u8 = if (data_len == 0) &[_]u8{} else if (data_ptr) |p| p[0..data_len] else return 5;

    const n_workers = common.resolveWorkers(num_docs, num_threads);
    const doc_counts = alloc.alloc(u64, num_docs) catch return 6;
    defer alloc.free(doc_counts);
    @memset(doc_counts, 0);

    const workers = alloc.alloc(HashWorkerArgs, n_workers) catch return 7;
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

    common.runWorkers(HashWorkerArgs, workers, processHashRange);
    for (workers) |w| {
        if (w.failed) return 9;
    }
    return common.finalizeCsr(out, doc_counts, workers);
}
