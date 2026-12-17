# Step 1: somewhere to keep the words

Transcribing is slow, so Kairos does it once per file and saves the answer. This step is the saving
part: `kairos/store.py`. SQLite is a whole database in one ordinary file, and Python can already
read it.

## What has to be stored

| About each file (`Media`) | About each word (`Word`) |
|---|---|
| sha256, path, duration, fps | text, start, end, confidence, speaker |

Every word also has to say which file it came from. An hour of talking is roughly 9,000 words.

## The SQL you need

The examples use a bookshelf, so the Kairos version is still yours to work out.

**Making tables.** Each column has a name, a type (`INTEGER`, `REAL`, `TEXT`) and optional rules.

```sql
CREATE TABLE IF NOT EXISTS shelf (
    id    INTEGER PRIMARY KEY,      -- SQLite numbers the rows for you
    label TEXT NOT NULL UNIQUE      -- required, and no two shelves share one
);
CREATE TABLE IF NOT EXISTS book (
    id       INTEGER PRIMARY KEY,
    shelf_id INTEGER NOT NULL REFERENCES shelf(id),   -- must be a real shelf
    title    TEXT NOT NULL,
    rating   REAL                   -- no NOT NULL, so it may be empty (None in Python)
);
```

**Putting rows in.** Always use `?` and pass the values separately. If you build the string
yourself, a word like `Gauss's` breaks it, because the apostrophe ends the SQL string early.

```python
conn.execute("INSERT INTO book (shelf_id, title) VALUES (?, ?)", (3, "Gauss's Law"))
conn.executemany("INSERT INTO book (shelf_id, title) VALUES (?, ?)", [(3, "A"), (3, "B")])
```

**Getting rows out.** Each row comes back as a tuple.

```python
conn.execute("SELECT title, rating FROM book WHERE shelf_id = ? ORDER BY title", (3,)).fetchall()
```

**Adding something that may already exist.** `ON CONFLICT` says what to do when a `UNIQUE` rule
would be broken. `excluded` is the row you tried to add. `RETURNING` hands back a column either way.

```python
row = conn.execute(
    "INSERT INTO shelf (label) VALUES (?) "
    "ON CONFLICT (label) DO UPDATE SET label = excluded.label RETURNING id",
    ("physics",),
).fetchone()
```

**All or nothing.** Changes inside `with conn:` are saved together at the end. If an error happens
inside, all of them are undone. Changes made outside it aren't saved until `conn.commit()`.

```python
with conn:
    conn.execute("DELETE FROM book WHERE shelf_id = ?", (3,))
    conn.executemany("INSERT INTO ...", new_books)
```

## Three things to decide

1. **What identifies a file?** The path changes when you move it. What doesn't?
2. **Which columns can be empty?** Read the comments in `kairos/types.py`.
3. **What can two words share?** In "very, very" the text repeats. Could two words in one file have
   the same start time? (Look at what `to_words` in `transcribe.py` does with a word it can't time.)

## Checking it

```powershell
uv run pytest tests/test_store.py
```
