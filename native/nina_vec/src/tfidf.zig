const std = @import("std");
const common = @import("common.zig");
const alloc = common.alloc;

/// Compact read-only open-addressing map from u64 hash -> i32 col_id.
const VocabTable = struct {
    keys: []u64,
    vals: []i32,
    mask: usize,

    fn build(hashes: []const u64) !VocabTable {
        var cap: usize = 16;
        while (cap < hashes.len * 2) cap <<= 1;
        const keys = try alloc.alloc(u64, cap);
        errdefer alloc.free(keys);
        const vals = try alloc.alloc(i32, cap);
        errdefer alloc.free(vals);
        @memset(keys, common.EMPTY_HASH);
        const mask = cap - 1;
        for (hashes, 0..) |h, idx| {
            var slot = @as(usize, @truncate(h)) & mask;
            while (keys[slot] != common.EMPTY_HASH and keys[slot] != h) {
                slot = (slot + 1) & mask;
            }
            keys[slot] = h;
            vals[slot] = @intCast(idx);
        }
        return .{ .keys = keys, .vals = vals, .mask = mask };
    }

    inline fn get(self: VocabTable, h: u64) ?i32 {
        var slot = @as(usize, @truncate(h)) & self.mask;
        while (true) {
            const k = self.keys[slot];
            if (k == h) return self.vals[slot];
            if (k == common.EMPTY_HASH) return null;
            slot = (slot + 1) & self.mask;
        }
    }

    fn deinit(self: *VocabTable) void {
        alloc.free(self.keys);
        alloc.free(self.vals);
    }
};

const DfWorkerArgs = struct {
    data: []const u8,
    offsets: []const u64,
    doc_start: usize,
    doc_end: usize,
    char_min: usize,
    char_max: usize,
    use_char: bool,
    word_min: usize,
    word_max: usize,
    use_word: bool,
    max_chars: usize,
    df_map: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    failed: bool = false,
};

fn processDfRange(args: *DfWorkerArgs) void {
    var scratch: common.DocScratch = .{};
    defer scratch.deinit();

    var d = args.doc_start;
    while (d < args.doc_end) : (d += 1) {
        const b_start: usize = @intCast(args.offsets[d]);
        const b_end: usize = @intCast(args.offsets[d + 1]);
        if (b_end < b_start or b_end > args.data.len) {
            args.failed = true;
            return;
        }
        if (!common.extractDocHashes(
            args.data[b_start..b_end],
            args.char_min,
            args.char_max,
            args.use_char,
            args.word_min,
            args.word_max,
            args.use_word,
            args.max_chars,
            &scratch,
        )) {
            args.failed = true;
            return;
        }
        const hs = scratch.hashes64.items;
        if (hs.len == 0) continue;
        std.mem.sort(u64, hs, {}, std.sort.asc(u64));
        var prev: u64 = common.EMPTY_HASH;
        for (hs) |h| {
            if (h == prev) continue;
            prev = h;
            const gop = args.df_map.getOrPut(alloc, h) catch {
                args.failed = true;
                return;
            };
            if (gop.found_existing) {
                gop.value_ptr.* += 1;
            } else {
                gop.value_ptr.* = 1;
            }
        }
    }
}

const VocabEntry = struct {
    hash: u64,
    df: u32,
};

fn vocabEntryDesc(_: void, a: VocabEntry, b: VocabEntry) bool {
    if (a.df != b.df) return a.df > b.df;
    return a.hash < b.hash;
}

pub fn fitVocab(
    data_ptr: ?[*]const u8,
    data_len: usize,
    offsets_ptr: ?[*]const u64,
    num_docs: usize,
    char_min: u32,
    char_max: u32,
    use_char: u32,
    word_min: u32,
    word_max: u32,
    use_word: u32,
    max_chars: u32,
    min_df: u32,
    max_features: u32,
    num_threads: u32,
    out_vocab: ?*common.NinaVocabResult,
) c_int {
    const out = out_vocab orelse return 1;
    out.* = .{ .hashes = null, .idf = null, .size = 0, .cap = 0 };
    if (num_docs == 0) return 0;

    const off_ptr = offsets_ptr orelse return 4;
    const offsets = off_ptr[0 .. num_docs + 1];
    const data: []const u8 = if (data_len == 0) &[_]u8{} else if (data_ptr) |p| p[0..data_len] else return 5;

    const n_workers = common.resolveWorkers(num_docs, num_threads);
    const workers = alloc.alloc(DfWorkerArgs, n_workers) catch return 7;
    defer {
        for (workers) |*w| w.df_map.deinit(alloc);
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
            .use_char = use_char != 0 and char_max > 0 and char_min <= char_max,
            .word_min = @intCast(word_min),
            .word_max = @intCast(word_max),
            .use_word = use_word != 0 and word_max > 0 and word_min <= word_max,
            .max_chars = @intCast(max_chars),
        };
    }

    common.runWorkers(DfWorkerArgs, workers, processDfRange);
    for (workers) |w| {
        if (w.failed) return 9;
    }

    var merged = &workers[0].df_map;
    for (workers[1..]) |*w| {
        var it = w.df_map.iterator();
        while (it.next()) |kv| {
            const gop = merged.getOrPut(alloc, kv.key_ptr.*) catch return 10;
            if (gop.found_existing) {
                gop.value_ptr.* += kv.value_ptr.*;
            } else {
                gop.value_ptr.* = kv.value_ptr.*;
            }
        }
    }

    const eff_min_df: u32 = if (min_df < 1) 1 else min_df;
    var entries: std.ArrayList(VocabEntry) = .empty;
    defer entries.deinit(alloc);

    var it = merged.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* >= eff_min_df) {
            entries.append(alloc, .{ .hash = kv.key_ptr.*, .df = kv.value_ptr.* }) catch return 11;
        }
    }
    if (entries.items.len == 0) return 0;

    std.mem.sort(VocabEntry, entries.items, {}, vocabEntryDesc);
    const keep_len: usize = if (max_features > 0 and entries.items.len > max_features)
        @intCast(max_features)
    else
        entries.items.len;

    const hashes = alloc.alloc(u64, keep_len) catch return 12;
    const idf = alloc.alloc(f32, keep_len) catch {
        alloc.free(hashes);
        return 13;
    };

    const nd_f: f64 = @floatFromInt(num_docs);
    for (entries.items[0..keep_len], 0..) |e, i| {
        hashes[i] = e.hash;
        const df_f: f64 = @floatFromInt(e.df);
        idf[i] = @floatCast(@log((1.0 + nd_f) / (1.0 + df_f)) + 1.0);
    }

    out.hashes = hashes.ptr;
    out.idf = idf.ptr;
    out.size = @intCast(keep_len);
    out.cap = @intCast(keep_len);
    return 0;
}

const TfidfWorkerArgs = struct {
    data: []const u8,
    offsets: []const u64,
    doc_start: usize,
    doc_end: usize,
    char_min: usize,
    char_max: usize,
    use_char: bool,
    word_min: usize,
    word_max: usize,
    use_word: bool,
    max_chars: usize,
    table: VocabTable,
    idf: []const f32,
    counts: []u64,
    indices: std.ArrayList(i32) = .empty,
    values: std.ArrayList(f32) = .empty,
    failed: bool = false,
};

fn processTfidfRange(args: *TfidfWorkerArgs) void {
    var scratch: common.DocScratch = .{};
    defer scratch.deinit();

    var d = args.doc_start;
    while (d < args.doc_end) : (d += 1) {
        const b_start: usize = @intCast(args.offsets[d]);
        const b_end: usize = @intCast(args.offsets[d + 1]);
        if (b_end < b_start or b_end > args.data.len) {
            args.failed = true;
            return;
        }
        if (!common.extractDocHashes(
            args.data[b_start..b_end],
            args.char_min,
            args.char_max,
            args.use_char,
            args.word_min,
            args.word_max,
            args.use_word,
            args.max_chars,
            &scratch,
        )) {
            args.failed = true;
            return;
        }
        scratch.hits32.clearRetainingCapacity();
        for (scratch.hashes64.items) |h| {
            if (args.table.get(h)) |col| {
                scratch.hits32.append(alloc, col) catch {
                    args.failed = true;
                    return;
                };
            }
        }
        const hits = scratch.hits32.items;
        if (hits.len == 0) {
            args.counts[d - args.doc_start] = 0;
            continue;
        }
        std.mem.sort(i32, hits, {}, std.sort.asc(i32));

        const row_start = args.values.items.len;
        var norm_sq: f64 = 0.0;
        var unique_count: u64 = 0;
        var idx_i: usize = 0;
        while (idx_i < hits.len) {
            const col = hits[idx_i];
            var cnt: u32 = 1;
            idx_i += 1;
            while (idx_i < hits.len and hits[idx_i] == col) : (idx_i += 1) {
                cnt += 1;
            }
            const tf: f64 = 1.0 + @log(@as(f64, @floatFromInt(cnt)));
            const w: f64 = tf * @as(f64, args.idf[@intCast(col)]);
            norm_sq += w * w;
            args.indices.append(alloc, col) catch {
                args.failed = true;
                return;
            };
            args.values.append(alloc, @floatCast(w)) catch {
                args.failed = true;
                return;
            };
            unique_count += 1;
        }
        if (norm_sq > 0.0) {
            const inv_norm: f32 = @floatCast(1.0 / @sqrt(norm_sq));
            for (args.values.items[row_start..]) |*v| {
                v.* *= inv_norm;
            }
        }
        args.counts[d - args.doc_start] = unique_count;
    }
}

pub fn transformCsr(
    data_ptr: ?[*]const u8,
    data_len: usize,
    offsets_ptr: ?[*]const u64,
    num_docs: usize,
    char_min: u32,
    char_max: u32,
    use_char: u32,
    word_min: u32,
    word_max: u32,
    use_word: u32,
    max_chars: u32,
    vocab_hashes_ptr: ?[*]const u64,
    vocab_idf_ptr: ?[*]const f32,
    vocab_size: usize,
    num_threads: u32,
    out_res: ?*common.NinaCsrResult,
) c_int {
    const out = out_res orelse return 1;
    out.* = .{
        .indptr = null,
        .indices = null,
        .values = null,
        .nnz = 0,
        .num_docs = @intCast(num_docs),
        .n_features = @intCast(vocab_size),
        .indptr_cap = 0,
        .data_cap = 0,
    };
    if (vocab_size > std.math.maxInt(i32)) return 2;
    if (num_docs == 0 or vocab_size == 0) {
        const indptr = alloc.alloc(i64, num_docs + 1) catch return 3;
        @memset(indptr, 0);
        out.indptr = indptr.ptr;
        out.indptr_cap = @intCast(num_docs + 1);
        return 0;
    }

    const off_ptr = offsets_ptr orelse return 4;
    const vh_ptr = vocab_hashes_ptr orelse return 5;
    const vi_ptr = vocab_idf_ptr orelse return 6;
    const offsets = off_ptr[0 .. num_docs + 1];
    const data: []const u8 = if (data_len == 0) &[_]u8{} else if (data_ptr) |p| p[0..data_len] else return 7;
    const vocab_hashes = vh_ptr[0..vocab_size];
    const vocab_idf = vi_ptr[0..vocab_size];

    var table = VocabTable.build(vocab_hashes) catch return 8;
    defer table.deinit();

    const n_workers = common.resolveWorkers(num_docs, num_threads);
    const doc_counts = alloc.alloc(u64, num_docs) catch return 9;
    defer alloc.free(doc_counts);
    @memset(doc_counts, 0);

    const workers = alloc.alloc(TfidfWorkerArgs, n_workers) catch return 10;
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
            .use_char = use_char != 0 and char_max > 0 and char_min <= char_max,
            .word_min = @intCast(word_min),
            .word_max = @intCast(word_max),
            .use_word = use_word != 0 and word_max > 0 and word_min <= word_max,
            .max_chars = @intCast(max_chars),
            .table = table,
            .idf = vocab_idf,
            .counts = doc_counts[ds..de],
        };
    }

    common.runWorkers(TfidfWorkerArgs, workers, processTfidfRange);
    for (workers) |w| {
        if (w.failed) return 11;
    }
    return common.finalizeCsr(out, doc_counts, workers);
}
