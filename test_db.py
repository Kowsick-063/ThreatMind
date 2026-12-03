from sqlalchemy import text

from backend.database import get_engine


def main() -> None:
    with get_engine().connect() as connection:
        result = connection.execute(text("SELECT version();"))
        print("Database connected successfully!")
        print(result.scalar())


if __name__ == "__main__":
    main()