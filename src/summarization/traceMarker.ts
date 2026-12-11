/**
 * Opens a summarization transcript, which embeds tool outputs as plain text.
 * Trace export recognizes the prefix and withholds the whole transcript
 * whenever tool output redaction applies.
 */
export const TRANSCRIPT_PREFIX = '<conversation-transcript>';
