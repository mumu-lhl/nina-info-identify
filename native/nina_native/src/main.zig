const common = @import("common.zig");
const hashing = @import("hashing.zig");
const tfidf = @import("tfidf.zig");
const zh = @import("zh.zig");

pub const NinaCsrResult = common.NinaCsrResult;
pub const NinaVocabResult = common.NinaVocabResult;
pub const NinaTextBatchResult = zh.NinaTextBatchResult;

pub export fn nina_version() u32 {
    return 3;
}

pub export fn nina_free_csr(res: ?*NinaCsrResult) void {
    common.freeCsr(res);
}

pub export fn nina_free_vocab(res: ?*NinaVocabResult) void {
    common.freeVocab(res);
}

pub export fn nina_free_text_batch(res: ?*NinaTextBatchResult) void {
    zh.freeTextBatch(res);
}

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
    return hashing.hashBatch(
        data_ptr,
        data_len,
        offsets_ptr,
        num_docs,
        char_min,
        char_max,
        char_features,
        word_min,
        word_max,
        word_features,
        max_chars,
        num_threads,
        out_res,
    );
}

pub export fn nina_tfidf_fit_vocab(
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
    out_vocab: ?*NinaVocabResult,
) c_int {
    return tfidf.fitVocab(
        data_ptr,
        data_len,
        offsets_ptr,
        num_docs,
        char_min,
        char_max,
        use_char,
        word_min,
        word_max,
        use_word,
        max_chars,
        min_df,
        max_features,
        num_threads,
        out_vocab,
    );
}

pub export fn nina_tfidf_transform(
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
    out_res: ?*NinaCsrResult,
) c_int {
    return tfidf.transformCsr(
        data_ptr,
        data_len,
        offsets_ptr,
        num_docs,
        char_min,
        char_max,
        use_char,
        word_min,
        word_max,
        use_word,
        max_chars,
        vocab_hashes_ptr,
        vocab_idf_ptr,
        vocab_size,
        num_threads,
        out_res,
    );
}

pub export fn nina_zh_norm_batch(
    data_ptr: ?[*]const u8,
    data_len: usize,
    offsets_ptr: ?[*]const u64,
    num_docs: usize,
    num_threads: u32,
    out_res: ?*NinaTextBatchResult,
) c_int {
    return zh.zhNormBatch(data_ptr, data_len, offsets_ptr, num_docs, num_threads, out_res);
}

pub export fn nina_pinyin_batch(
    data_ptr: ?[*]const u8,
    data_len: usize,
    offsets_ptr: ?[*]const u64,
    num_docs: usize,
    num_threads: u32,
    out_res: ?*NinaTextBatchResult,
) c_int {
    return zh.pinyinBatch(data_ptr, data_len, offsets_ptr, num_docs, num_threads, out_res);
}
