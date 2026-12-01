-- Export JP+EN distinct works (with primary recording title, artist, duration,
-- and recording-work performance attributes) for:
--   (a) true version / cover / sibling pairs (same work_gid)
--   (b) minimal-edit & shared-motif hard negatives (distinct work_gid!)
\set ON_ERROR_STOP on

COPY (
    WITH jp_recordings AS (
        SELECT
            w.gid AS work_gid,
            w.name AS work_name,
            r.gid AS rec_gid,
            r.name AS rec_name,
            ac.name AS artist_name,
            r.length AS length_ms,
            r.video AS is_video,
            coalesce(string_agg(DISTINCT lat.name, ','), '') AS attrs
        FROM recording r
        JOIN artist_credit ac ON ac.id = r.artist_credit
        JOIN l_recording_work lrw ON lrw.entity0 = r.id
        JOIN work w ON w.id = lrw.entity1
        LEFT JOIN link_attribute la ON la.link = lrw.link
        LEFT JOIN link_attribute_type lat ON lat.id = la.attribute_type
        WHERE (
            r.name ~ '[\u3040-\u30ff\u4e00-\u9fff]'
            OR w.name ~ '[\u3040-\u30ff\u4e00-\u9fff]'
            OR ac.name ~ '[\u3040-\u30ff\u4e00-\u9fff]'
        )
        GROUP BY w.gid, w.name, r.gid, r.name, ac.name, r.length, r.video
        LIMIT 300000
    )
    SELECT
        work_gid,
        replace(replace(work_name, E'\t', ' '), E'\n', ' '),
        rec_gid,
        replace(replace(rec_name, E'\t', ' '), E'\n', ' '),
        replace(replace(artist_name, E'\t', ' '), E'\n', ' '),
        coalesce(length_ms::text, ''),
        CASE WHEN is_video THEN '1' ELSE '0' END,
        attrs
    FROM jp_recordings
) TO STDOUT WITH (FORMAT text, DELIMITER E'\t');
