-- Export rich JP+EN song translation, version, and distinct-work pools from
-- local MusicBrainz Postgres for Softmatch v20 Cross-Encoder + GBDT training.
--
-- Usage:
--   mkdir -p /tmp/lm_v20
--   docker exec -i musicbrainz-docker-db-1 psql -U musicbrainz -d musicbrainz_db < mb_v20_export.sql
\set ON_ERROR_STOP on

-- 1. Works with aliases (focusing on CJK / JP-domain + EN works that have >= 1 alias)
-- Outputs: work_gid, work_name, alias_name, alias_locale, sample_artist, sample_len_ms
COPY (
    WITH jp_or_en_works AS (
        SELECT DISTINCT w.id, w.gid, w.name
        FROM work w
        JOIN work_alias wa ON wa.work = w.id
        WHERE wa.name <> w.name
          AND (
              w.name ~ '[\u3040-\u30ff\u4e00-\u9fff]'
              OR wa.name ~ '[\u3040-\u30ff\u4e00-\u9fff]'
              OR wa.locale IN ('ja', 'en', 'zh', 'zh_Hans', 'zh_Hant')
          )
    ),
    work_sample AS (
        SELECT DISTINCT ON (lrw.entity1)
            lrw.entity1 AS work_id,
            ac.name AS artist,
            r.length AS length_ms
        FROM l_recording_work lrw
        JOIN jp_or_en_works jw ON jw.id = lrw.entity1
        JOIN recording r ON r.id = lrw.entity0
        JOIN artist_credit ac ON ac.id = r.artist_credit
        ORDER BY lrw.entity1, (r.length IS NULL), r.id
    )
    SELECT
        jw.gid,
        replace(replace(jw.name, E'\t', ' '), E'\n', ' '),
        replace(replace(wa.name, E'\t', ' '), E'\n', ' '),
        coalesce(wa.locale, ''),
        replace(replace(coalesce(ws.artist, ''), E'\t', ' '), E'\n', ' '),
        coalesce(ws.length_ms::text, '')
    FROM jp_or_en_works jw
    JOIN work_alias wa ON wa.work = jw.id
    LEFT JOIN work_sample ws ON ws.work_id = jw.id
    WHERE wa.name <> jw.name
) TO STDOUT WITH (FORMAT text, DELIMITER E'\t');
