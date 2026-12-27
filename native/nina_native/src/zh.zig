const std = @import("std");
const common = @import("common.zig");
const tables = @import("zh_tables.zig");
const alloc = common.alloc;

/// C ABI result holding a concatenated UTF-8 byte buffer + u64 offsets (len = num_docs + 1).
pub const NinaTextBatchResult = extern struct {
    data: ?[*]u8,
    offsets: ?[*]u64,
    data_len: u64,
    num_docs: u64,
    data_cap: u64,
    offsets_cap: u64,
};

inline fn lookupT2S(cp: u21) u21 {
    const tbl = &tables.t2s_table;
    var lo: usize = 0;
    var hi: usize = tbl.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const entry = tbl[mid];
        if (entry.src == cp) return entry.dst;
        if (entry.src < cp) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return cp;
}

inline fn lookupPinyin(cp: u21) ?[]const u8 {
    const tbl = &tables.pinyin_table;
    var lo: usize = 0;
    var hi: usize = tbl.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const entry = tbl[mid];
        if (entry.cp == cp) return entry.py;
        if (entry.cp < cp) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return null;
}

inline fn isCjkIdeograph(cp: u21) bool {
    return (cp >= 0x3400 and cp <= 0x4DBF) or
        (cp >= 0x4E00 and cp <= 0x9FFF) or
        (cp >= 0xF900 and cp <= 0xFAFF);
}

inline fn isFillerNoise(cp: u21) bool {
    return switch (cp) {
        '·', '•', '‧', '․', '∙', '・', '*', '_', '~', '`', '|', '/', '\\', '^',
        '—', '–', '-', '+', '=', '★', '☆', '◆', '◇', '■', '□', '●', '○',
        '❤', '♥', 0x1F525, 0x1F4B0, 0x1F381 => true,
        else => false,
    };
}

inline fn decodeOneUtf8(bytes: []const u8, pos: usize) struct { cp: u21, len: usize } {
    const b0 = bytes[pos];
    if (b0 < 0x80) return .{ .cp = b0, .len = 1 };
    const step = common.utf8Step(b0);
    if (pos + step > bytes.len) return .{ .cp = b0, .len = 1 };
    const cp = std.unicode.utf8Decode(bytes[pos .. pos + step]) catch return .{ .cp = b0, .len = 1 };
    return .{ .cp = cp, .len = step };
}

inline fn appendUtf8(buf: *std.ArrayList(u8), cp: u21) bool {
    var tmp: [4]u8 = undefined;
    const len = std.unicode.utf8Encode(cp, &tmp) catch return true;
    buf.appendSlice(alloc, tmp[0..len]) catch return false;
    return true;
}

const ZhMode = enum { norm, pinyin };

const ZhWorkerArgs = struct {
    data: []const u8,
    offsets: []const u64,
    doc_start: usize,
    doc_end: usize,
    mode: ZhMode,
    out_bytes: std.ArrayList(u8) = .empty,
    out_lens: []u64,
    failed: bool = false,
};

fn processZhRange(args: *ZhWorkerArgs) void {
    var cp_buf: std.ArrayList(u21) = .empty;
    defer cp_buf.deinit(alloc);

    var d = args.doc_start;
    while (d < args.doc_end) : (d += 1) {
        const b_start: usize = @intCast(args.offsets[d]);
        const b_end: usize = @intCast(args.offsets[d + 1]);
        if (b_end < b_start or b_end > args.data.len) {
            args.failed = true;
            return;
        }
        const doc = args.data[b_start..b_end];
        const row_start = args.out_bytes.items.len;

        if (args.mode == .norm) {
            cp_buf.clearRetainingCapacity();
            var pos: usize = 0;
            while (pos < doc.len) {
                const dec = decodeOneUtf8(doc, pos);
                pos += dec.len;
                cp_buf.append(alloc, lookupT2S(dec.cp)) catch {
                    args.failed = true;
                    return;
                };
            }
            const cps = cp_buf.items;
            var i: usize = 0;
            while (i < cps.len) {
                // Skip 1..3 consecutive filler punctuation chars sandwiched between CJK chars.
                if (i > 0 and isCjkIdeograph(cps[i - 1]) and isFillerNoise(cps[i])) {
                    var j = i;
                    while (j < cps.len and j - i < 3 and isFillerNoise(cps[j])) : (j += 1) {}
                    if (j < cps.len and isCjkIdeograph(cps[j])) {
                        i = j;
                        continue;
                    }
                }
                if (!appendUtf8(&args.out_bytes, cps[i])) {
                    args.failed = true;
                    return;
                }
                i += 1;
            }
        } else {
            var pos: usize = 0;
            var wrote_any = false;
            while (pos < doc.len) {
                const dec = decodeOneUtf8(doc, pos);
                pos += dec.len;
                if (!isCjkIdeograph(dec.cp)) continue;
                const simp = lookupT2S(dec.cp);
                const py = lookupPinyin(simp) orelse lookupPinyin(dec.cp) orelse continue;
                if (wrote_any) {
                    args.out_bytes.append(alloc, ' ') catch {
                        args.failed = true;
                        return;
                    };
                }
                args.out_bytes.appendSlice(alloc, py) catch {
                    args.failed = true;
                    return;
                };
                wrote_any = true;
            }
        }

        args.out_lens[d - args.doc_start] = @intCast(args.out_bytes.items.len - row_start);
    }
}

pub fn freeTextBatch(res: ?*NinaTextBatchResult) void {
    const r = res orelse return;
    if (r.data) |p| {
        alloc.free(p[0..@intCast(r.data_cap)]);
        r.data = null;
    }
    if (r.offsets) |p| {
        alloc.free(p[0..@intCast(r.offsets_cap)]);
        r.offsets = null;
    }
    r.data_len = 0;
    r.data_cap = 0;
    r.offsets_cap = 0;
}

fn runZhBatch(
    data_ptr: ?[*]const u8,
    data_len: usize,
    offsets_ptr: ?[*]const u64,
    num_docs: usize,
    num_threads: u32,
    mode: ZhMode,
    out_res: ?*NinaTextBatchResult,
) c_int {
    const out = out_res orelse return 1;
    out.* = .{
        .data = null,
        .offsets = null,
        .data_len = 0,
        .num_docs = @intCast(num_docs),
        .data_cap = 0,
        .offsets_cap = 0,
    };
    if (num_docs == 0) {
        const off = alloc.alloc(u64, 1) catch return 2;
        off[0] = 0;
        out.offsets = off.ptr;
        out.offsets_cap = 1;
        return 0;
    }
    const off_ptr = offsets_ptr orelse return 3;
    const offsets = off_ptr[0 .. num_docs + 1];
    const data: []const u8 = if (data_len == 0) &[_]u8{} else if (data_ptr) |p| p[0..data_len] else return 4;

    const n_workers = common.resolveWorkers(num_docs, num_threads);
    const out_lens = alloc.alloc(u64, num_docs) catch return 5;
    defer alloc.free(out_lens);
    @memset(out_lens, 0);

    const workers = alloc.alloc(ZhWorkerArgs, n_workers) catch return 6;
    defer {
        for (workers) |*w| w.out_bytes.deinit(alloc);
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
            .mode = mode,
            .out_lens = out_lens[ds..de],
        };
    }

    common.runWorkers(ZhWorkerArgs, workers, processZhRange);
    for (workers) |w| {
        if (w.failed) return 7;
    }

    const final_offsets = alloc.alloc(u64, num_docs + 1) catch return 8;
    final_offsets[0] = 0;
    var total_bytes: u64 = 0;
    for (out_lens, 0..) |l, i| {
        total_bytes += l;
        final_offsets[i + 1] = total_bytes;
    }

    const total_usize: usize = @intCast(total_bytes);
    if (total_usize == 0) {
        out.offsets = final_offsets.ptr;
        out.offsets_cap = @intCast(num_docs + 1);
        return 0;
    }
    const final_data = alloc.alloc(u8, total_usize) catch {
        alloc.free(final_offsets);
        return 9;
    };
    var cursor: usize = 0;
    for (workers) |w| {
        const len = w.out_bytes.items.len;
        @memcpy(final_data[cursor .. cursor + len], w.out_bytes.items);
        cursor += len;
    }
    out.data = final_data.ptr;
    out.offsets = final_offsets.ptr;
    out.data_len = total_bytes;
    out.data_cap = total_bytes;
    out.offsets_cap = @intCast(num_docs + 1);
    return 0;
}

pub fn zhNormBatch(
    data_ptr: ?[*]const u8,
    data_len: usize,
    offsets_ptr: ?[*]const u64,
    num_docs: usize,
    num_threads: u32,
    out_res: ?*NinaTextBatchResult,
) c_int {
    return runZhBatch(data_ptr, data_len, offsets_ptr, num_docs, num_threads, .norm, out_res);
}

pub fn pinyinBatch(
    data_ptr: ?[*]const u8,
    data_len: usize,
    offsets_ptr: ?[*]const u64,
    num_docs: usize,
    num_threads: u32,
    out_res: ?*NinaTextBatchResult,
) c_int {
    return runZhBatch(data_ptr, data_len, offsets_ptr, num_docs, num_threads, .pinyin, out_res);
}
