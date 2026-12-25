-- Change the features of the row used by examples/db-inference-request.json.
--
-- The request asks for feature_id = 'img-zeros'.  After this UPDATE the same
-- request returns different logits (the input tensor is now all 0.5 instead of
-- all 0.0), and the response's parameters.feature_id/feature_source still point
-- to the database row.
--
-- How to run it (inside the cluster, using the credentials from the Secret):
--   kubectl exec -i deploy/inference-db -- sh -c \
--     'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < examples/db-change-features.sql
-- (or `kubectl exec -it deploy/inference-db -- psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"`,
--  paste the UPDATE, then re-run examples/db-inference-request.json).
-- From outside the cluster:
--   kubectl port-forward svc/inference-db 5432:5432
--   PGPASSWORD=inference-test-pass-2026 psql -h 127.0.0.1 -U inference -d features -f examples/db-change-features.sql

UPDATE features
   SET description = 'all-half input: 3x224x224 filled with 0.5 (changed by db-change-features.sql)',
       data = ARRAY(SELECT 0.5::real FROM generate_series(1, 150528))
 WHERE id = 'img-zeros';

-- Roll the row back to all zeros:
-- UPDATE features
--    SET description = 'all-zero input: 3x224x224 zeros',
--        data = ARRAY(SELECT 0.0::real FROM generate_series(1, 150528))
--  WHERE id = 'img-zeros';
