-- A executer par un administrateur PostgreSQL; ne configure aucun mot de passe.
-- Le rôle groupé n'a pas de login. Attribuer ensuite ce rôle au login local choisi.
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'bi_powerbi_reader') THEN
    CREATE ROLE bi_powerbi_reader NOLOGIN;
  END IF;
END $$;
GRANT CONNECT ON DATABASE smart_banking_db TO bi_powerbi_reader;
GRANT USAGE ON SCHEMA bi TO bi_powerbi_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA bi TO bi_powerbi_reader;
-- Après création du login personnel: GRANT bi_powerbi_reader TO <login_local>;
-- Les identifiants et le mot de passe restent hors du dépôt.
