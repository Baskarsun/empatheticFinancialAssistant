from db_connection_pool import get_connection, release_connection, CONFIGS


def execute_sql(alias: str, sql: str, fetch: bool = False):
    conn = get_connection(alias)
    try:
        cur = conn.cursor()
        cur.execute(sql)
        if fetch:
            result = cur.fetchall()
            response = "\n".join(str(row) for row in result)
            response += "\n <<End of Statement>>"

            return response
        else:
            conn.commit()
            return "Success"
    except Exception as e:
        return f"Error: {str(e)}"
    finally:
        release_connection(alias, conn)

def get_schema(alias: str):
    conn = get_connection(alias)
    config = CONFIGS[alias]
    cur = conn.cursor()
    try:
        if config["type"] == "sqlite":
            cur.execute("SELECT sql FROM sqlite_master WHERE type='table';")
        elif config["type"] == "postgres":
            cur.execute("""
                SELECT table_name, column_name, data_type 
                FROM information_schema.columns 
                ORDER BY table_name, ordinal_position
            """)
        elif config["type"] == "oracle":
            cur.execute("""
                SELECT table_name, column_name, data_type 
                FROM user_tab_columns
            """)
        elif config["type"] == "snowflake":
            cur.execute("""
                SELECT table_name, column_name, data_type 
                FROM information_schema.columns
            """)
        elif config["type"] == "databricks":
            cur.execute("SHOW TABLES")
        else:
            return "Schema inspection not supported."
        
        return "\n".join(str(row) for row in cur.fetchall())
    except Exception as e:
        return f"Schema error: {str(e)}"
    finally:
        release_connection(alias, conn)
