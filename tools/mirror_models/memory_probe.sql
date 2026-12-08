SET anofox_tabfm_device='cpu';
 SET anofox_tabfm_threads=2;
 SET threads=2;
 SET anofox_tabfm_cache_dir='/home/jr/.cache/anofox-tabfm';
 CREATE TABLE t AS SELECT i AS row_id, (i % 3)::VARCHAR AS y,
        sin(i * 0.37) + (i % 3) AS a, cos(i * 0.11) * (i % 3) AS b,
        (i * 7 % 11)::DOUBLE AS c FROM range(200) r(i);

        CREATE TABLE ctx AS SELECT * FROM t WHERE row_id < 150;

        CREATE TABLE qry AS SELECT * EXCLUDE (y) FROM t WHERE row_id >= 150;

        CREATE TABLE rctx AS SELECT row_id, 2 * a + 0.5 * c AS target, b, c,
        (row_id % 3)::DOUBLE AS k FROM t WHERE row_id < 150;

        CREATE TABLE rqry AS SELECT row_id, b, c, (row_id % 3)::DOUBLE AS k FROM t WHERE row_id >= 150;

        SELECT count(*) FROM tabfm_classify('ctx','y',test := 'qry',model := 'kumo-tabular-medium');
SELECT count(*) FROM tabfm_classify('ctx','y',test := 'qry',model := 'kumo-tabular-medium');
SELECT count(*) FROM tabfm_classify('ctx','y',test := 'qry',model := 'kumo-tabular-medium');
SELECT count(*) FROM tabfm_classify('ctx','y',test := 'qry',model := 'kumo-tabular-medium');

