"""Read-only audit of the three MovieLens 1M source tables."""

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

SCHEMAS = {
    "ratings.dat": ("user_id:int", "movie_id:int", "rating:int", "timestamp:int"),
    "movies.dat": ("movie_id:int", "title:str", "genres:str"),
    "users.dat": ("user_id:int", "gender:str", "age:int", "occupation:int", "zip_code:str"),
}
GENRES = {
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary",
    "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
    "Thriller", "War", "Western",
}


def _integer(value: str) -> int:
    if not value.isascii() or not value.isdecimal():
        raise ValueError("expected an unsigned decimal integer")
    return int(value)


def _read_table(path: Path, issues: Counter, stats: dict) -> Iterator[list[str]]:
    """Yield complete, decoded fields; report errors without exposing raw values."""
    if not path.is_file():
        issues["missing_file"] += 1
        return
    encoding = "latin-1" if path.name == "movies.dat" else "ascii"
    stats["encoding"] = encoding
    stats["non_ascii_rows"] = 0
    stats["invalid_utf8_rows"] = 0
    seen = set()
    with path.open("rb") as stream:
        for raw in stream:
            stats["records"] += 1
            raw = raw.rstrip(b"\r\n")
            if raw in seen:
                issues["duplicate_records"] += 1
            seen.add(raw)
            if not raw.isascii():
                stats["non_ascii_rows"] += 1
                try:
                    raw.decode("utf-8")
                except UnicodeDecodeError:
                    stats["invalid_utf8_rows"] += 1
            try:
                line = raw.decode(encoding)
            except UnicodeDecodeError:
                issues["invalid_encoding"] += 1
                continue
            if any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in line):
                issues["control_character"] += 1
            fields = line.split("::")
            if len(fields) != len(SCHEMAS[path.name]):
                issues["invalid_schema"] += 1
                continue
            if any(not field.strip() for field in fields):
                issues["missing_values"] += 1
                continue
            yield fields
    if not stats["records"]:
        issues["empty_file"] += 1


def validate_dataset(raw_dir: Path) -> dict:
    """Return aggregate checks and counts, including invalid rows, without modifying files."""
    tables = {name: {"schema": list(schema), "records": 0} for name, schema in SCHEMAS.items()}
    issues = {name: Counter() for name in SCHEMAS}
    users, movies, rated_users, rated_movies, pairs = set(), set(), set(), set(), set()
    ratings_per_user = Counter()
    min_rating = max_rating = min_timestamp = max_timestamp = None

    for name, ids, upper in (("users.dat", users, 6040), ("movies.dat", movies, 3952)):
        errors = issues[name]
        for fields in _read_table(raw_dir / name, errors, tables[name]):
            try:
                entity_id = _integer(fields[0])
                if name == "users.dat":
                    age, occupation = _integer(fields[2]), _integer(fields[3])
            except ValueError:
                errors["invalid_type"] += 1
                continue
            if not 1 <= entity_id <= upper:
                errors["invalid_id"] += 1
            if entity_id in ids:
                errors["duplicate_primary_key"] += 1
            ids.add(entity_id)
            if name == "users.dat":
                if fields[1] not in {"M", "F"} or age not in {1, 18, 25, 35, 45, 50, 56}:
                    errors["invalid_demographics"] += 1
                if not 0 <= occupation <= 20:
                    errors["invalid_occupation"] += 1
            elif not set(fields[2].split("|")).issubset(GENRES):
                errors["invalid_genre"] += 1

    errors = issues["ratings.dat"]
    for fields in _read_table(raw_dir / "ratings.dat", errors, tables["ratings.dat"]):
        try:
            user_id, movie_id, rating, timestamp = map(_integer, fields)
        except ValueError:
            errors["invalid_type"] += 1
            continue
        if not 1 <= user_id <= 6040 or not 1 <= movie_id <= 3952:
            errors["invalid_id"] += 1
        if not 1 <= rating <= 5:
            errors["rating_out_of_range"] += 1
        if not 0 < timestamp <= 253402300799:  # Unix seconds, through year 9999 UTC.
            errors["invalid_timestamp"] += 1
        if user_id not in users:
            errors["unknown_user"] += 1
        if movie_id not in movies:
            errors["unknown_movie"] += 1
        pair = (user_id, movie_id)
        if pair in pairs:
            errors["duplicate_user_item"] += 1
        pairs.add(pair)
        rated_users.add(user_id)
        rated_movies.add(movie_id)
        ratings_per_user[user_id] += 1
        min_rating = rating if min_rating is None else min(min_rating, rating)
        max_rating = rating if max_rating is None else max(max_rating, rating)
        min_timestamp = timestamp if min_timestamp is None else min(min_timestamp, timestamp)
        max_timestamp = timestamp if max_timestamp is None else max(max_timestamp, timestamp)

    for name, counts in issues.items():
        tables[name]["issues"] = dict(counts)
    return {
        "valid": not any(issues.values()),
        "tables": tables,
        "counts": {
            "catalog_users": len(users), "catalog_movies": len(movies),
            "rated_users": len(rated_users), "rated_movies": len(rated_movies),
            "unrated_catalog_movies": len(movies - rated_movies),
            "unique_user_item_pairs": len(pairs),
            "min_ratings_per_user": min(ratings_per_user.values(), default=0),
            "users_without_rating": len(users - rated_users),
        },
        "rating_range": [min_rating, max_rating],
        "timestamp_range": [min_timestamp, max_timestamp],
    }
