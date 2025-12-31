import os
import yaml
import sqlite3
import psycopg2
import cx_Oracle
import snowflake.connector
from databricks import sql as dbsql
from psycopg2 import pool as pg_pool
from dotenv import load_dotenv

load_dotenv()

POOLS = {}
CONFIGS = {}

def load_configs(config_dir=os.getenv("dbConfigDir")):
    for file in os.listdir(config_dir):
        if file.endswith(".yaml"):
            path = os.path.join(config_dir, file)
            with open(path, "r") as f:
                raw = yaml.safe_load(f)
                alias = raw["alias"]
                CONFIGS[alias] = _resolve_env_vars(raw)

def _resolve_env_vars(config):
    return {k: os.getenv(v[2:-1]) if isinstance(v, str) and v.startswith("${") else v
            for k, v in config.items()}


def get_connection(alias):
    config = CONFIGS.get(alias)
    if not config:
        raise ValueError(f"No config for alias: {alias}")
    
    db_type = config["type"]
    
    if db_type == "sqlite":
        return sqlite3.connect(config["database"])
    
    if db_type == "postgres":
        if alias not in POOLS:
            POOLS[alias] = pg_pool.SimpleConnectionPool(
                minconn=1, maxconn=5,
                host=config["host"],
                user=config["user"],
                password=config["password"],
                database=config["database"],
                port=config.get("port", 5432)
            )
        return POOLS[alias].getconn()
    
    if db_type == "oracle":
        dsn = cx_Oracle.makedsn(config["host"], config["port"], service_name=config["service_name"])
        return cx_Oracle.connect(user=config["user"], password=config["password"], dsn=dsn)

    if db_type == "snowflake":
        return snowflake.connector.connect(
            user=config["user"],
            password=config["password"],
            account=config["account"],
            warehouse=config["warehouse"],
            database=config["database"],
            schema=config["schema"]
        )

    if db_type == "databricks":
        return dbsql.connect(
            server_hostname=config["host"],
            http_path=config["http_path"],
            access_token=config["token"]
        )

    raise ValueError(f"Unsupported DB type: {db_type}")

def release_connection(alias, conn):
    config = CONFIGS[alias]
    if config["type"] == "postgres" and alias in POOLS:
        POOLS[alias].putconn(conn)
