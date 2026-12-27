const std = @import("std");

pub const alloc = std.heap.c_allocator;

pub const CHAR_SEED: u64 = 0x517cc1b727220a95;
pub const WORD_SEED: u64 = 0x9e3779b97f4a7c15;
pub const EMPTY_HASH: u64 = std.math.maxInt(u64);

/// C ABI result holding a canonical sorted CSR matrix with float32 values.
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

/// C ABI result holding a fitted TF-IDF vocabulary (64-bit hashes + smooth IDF).
pub const NinaVocabResult = extern struct {
    hashes: ?[*]u64,
    idf: ?[*]f32,
    size: u64,
    cap: u64,
};

/// Fast UTF-8 byte-length lookup for the leading byte. Invalid bytes advance by 1.
pub inline fn utf8Step(b: u8) usize {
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

pub inline fn isWordStart(bytes: []const u8, pos: usize) bool {
    const b = bytes[pos];
    if (b < 0x80) return isAsciiWordByte(b);
    if (b == 0xE3 and pos + 2 < bytes.len and bytes[pos + 1] == 0x80) return false;
    if (b == 0xEF and pos + 2 < bytes.len and (bytes[pos + 1] == 0xBC or bytes[pos + 1] == 0xBD)) {
        return false;
    }
    if (b == 0xE2 and pos + 2 < bytes.len and bytes[pos + 1] == 0x80) return false;
    return true;
}

pub inline fn mixHash(h: u64) u64 {
    // Avoid colliding with sentinel EMPTY_HASH.
    return if (h == EMPTY_HASH) h ^ 1 else h;
}

pub const TokenSpan = struct {
    start: u32,
    end: u32,
};

pub const DocScratch = struct {
    cp_offsets: std.ArrayList(u32) = .empty,
    word_spans: std.ArrayList(TokenSpan) = .empty,
    hashes64: std.ArrayList(u64) = .empty,
    hits32: std.ArrayList(i32) = .empty,

    pub fn deinit(self: *DocScratch) void {
        self.cp_offsets.deinit(alloc);
        self.word_spans.deinit(alloc);
        self.hashes64.deinit(alloc);
        self.hits32.deinit(alloc);
    }
};

/// Clip UTF-8 document to at most `max_chars` codepoints and populate `cp_offsets`.
pub fn collectCodepoints(doc: []const u8, max_chars: usize, cp_offsets: *std.ArrayList(u32)) ?struct {
    clipped: []const u8,
    cp_count: usize,
} {
    cp_offsets.clearRetainingCapacity();
    cp_offsets.append(alloc, 0) catch return null;
    var pos: usize = 0;
    var cp_count: usize = 0;
    while (pos < doc.len) {
        if (max_chars > 0 and cp_count >= max_chars) break;
        const step = utf8Step(doc[pos]);
        const next = if (pos + step <= doc.len) pos + step else doc.len;
        pos = next;
        cp_count += 1;
        cp_offsets.append(alloc, @intCast(pos)) catch return null;
    }
    return .{ .clipped = doc[0..pos], .cp_count = cp_count };
}

/// Tokenize word spans in `clipped_doc` (ASCII word chars + non-punct UTF-8 chars).
pub fn collectWordSpans(clipped_doc: []const u8, word_spans: *std.ArrayList(TokenSpan)) bool {
    word_spans.clearRetainingCapacity();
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
            }) catch return false;
        }
    }
    return true;
}

/// Extract all 64-bit Wyhash feature keys (char n-grams + word n-grams) for one doc.
pub fn extractDocHashes(
    doc: []const u8,
    char_min: usize,
    char_max: usize,
    use_char: bool,
    word_min: usize,
    word_max: usize,
    use_word: bool,
    max_chars: usize,
    scratch: *DocScratch,
) bool {
    scratch.hashes64.clearRetainingCapacity();
    const cp = collectCodepoints(doc, max_chars, &scratch.cp_offsets) orelse return false;

    if (use_char and cp.cp_count >= char_min) {
        const max_n = @min(char_max, cp.cp_count);
        var n = char_min;
        while (n <= max_n) : (n += 1) {
            const limit = cp.cp_count - n + 1;
            var i: usize = 0;
            while (i < limit) : (i += 1) {
                const s = scratch.cp_offsets.items[i];
                const e = scratch.cp_offsets.items[i + n];
                const h = mixHash(std.hash.Wyhash.hash(CHAR_SEED, cp.clipped[s..e]));
                scratch.hashes64.append(alloc, h) catch return false;
            }
        }
    }

    if (use_word and cp.clipped.len > 0) {
        if (!collectWordSpans(cp.clipped, &scratch.word_spans)) return false;
        const wcount = scratch.word_spans.items.len;
        if (wcount >= word_min) {
            const max_wn = @min(word_max, wcount);
            var n = word_min;
            while (n <= max_wn) : (n += 1) {
                const limit = wcount - n + 1;
                var i: usize = 0;
                while (i < limit) : (i += 1) {
                    var hasher = std.hash.Wyhash.init(WORD_SEED);
                    var k: usize = 0;
                    while (k < n) : (k += 1) {
                        if (k > 0) hasher.update(" ");
                        const sp = scratch.word_spans.items[i + k];
                        hasher.update(cp.clipped[sp.start..sp.end]);
                    }
                    const h = mixHash(hasher.final());
                    scratch.hashes64.append(alloc, h) catch return false;
                }
            }
        }
    }
    return true;
}

pub fn resolveWorkers(num_docs: usize, num_threads: u32) usize {
    const auto_threads: usize = std.Thread.getCpuCount() catch 1;
    var n_workers: usize = if (num_threads == 0) auto_threads else @intCast(num_threads);
    if (n_workers < 1) n_workers = 1;
    if (n_workers > 64) n_workers = 64;
    if (num_docs < 512) n_workers = 1;
    if (n_workers > num_docs) n_workers = num_docs;
    return n_workers;
}

pub fn runWorkers(comptime WorkerT: type, workers: []WorkerT, comptime func: fn (*WorkerT) void) void {
    if (workers.len == 1) {
        func(&workers[0]);
        return;
    }
    var threads: [63]std.Thread = undefined;
    var spawned: usize = 0;
    for (workers[1..]) |*w| {
        threads[spawned] = std.Thread.spawn(.{}, func, .{w}) catch {
            func(w);
            continue;
        };
        spawned += 1;
    }
    func(&workers[0]);
    for (threads[0..spawned]) |t| t.join();
}

pub fn finalizeCsr(
    out: *NinaCsrResult,
    doc_counts: []const u64,
    workers: anytype,
) c_int {
    const num_docs = doc_counts.len;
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
    out.indptr_cap = @intCast(num_docs + 1);
    out.data_cap = total_nnz;
    return 0;
}

pub fn freeCsr(res: ?*NinaCsrResult) void {
    const r = res orelse return;
    if (r.indptr) |p| {
        alloc.free(p[0..@intCast(r.indptr_cap)]);
        r.indptr = null;
    }
    if (r.indices) |p| {
        alloc.free(p[0..@intCast(r.data_cap)]);
        r.indices = null;
    }
    if (r.values) |p| {
        alloc.free(p[0..@intCast(r.data_cap)]);
        r.values = null;
    }
    r.nnz = 0;
    r.indptr_cap = 0;
    r.data_cap = 0;
}

pub fn freeVocab(res: ?*NinaVocabResult) void {
    const r = res orelse return;
    if (r.hashes) |p| {
        alloc.free(p[0..@intCast(r.cap)]);
        r.hashes = null;
    }
    if (r.idf) |p| {
        alloc.free(p[0..@intCast(r.cap)]);
        r.idf = null;
    }
    r.size = 0;
    r.cap = 0;
}
