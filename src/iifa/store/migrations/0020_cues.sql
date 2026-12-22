-- Schema version 20: the cues of a fact.
--
-- With [extraction] cues on, an extracted fact keeps the short words and
-- phrases the model gave for the situations it serves in, one per line.
-- They are read only into the fact's lexical document and the text its
-- vector embeds: never shown, never a value, never compared, never sent to
-- a model. They are not part of the fact record, and forget deletes them
-- with the row (P5).

ALTER TABLE facts ADD COLUMN cues TEXT;
