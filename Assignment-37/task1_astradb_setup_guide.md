# Task 1: Getting Started with AstraDB (DataStax)

These steps are done once in the DataStax web console. The screens change over time, so the names below describe the idea; the exact menu labels may differ slightly.

## 1. Create a DataStax Astra account

1. Go to **https://astra.datastax.com** and choose **Sign up** (a free plan is available).
2. Sign up with Google, GitHub or an email address and confirm your email if asked.

## 2. Create a vector database

1. In the Astra console choose **Create database**.
2. Choose the **Serverless (Vector)** database type.
3. Enter a database name (for example `pdf-rag-db`), pick a cloud provider and a region close to you.
4. Keep the default keyspace (`default_keyspace`) unless you want your own.
5. Click **Create** and wait until the status becomes **Active**.

> You do **not** need to create a collection by hand. `AstraDBVectorStore` creates the collection `pdf_query_rag` on first use, with the vector dimension taken from the embedding model (384 for `all-MiniLM-L6-v2`).

## 3. Generate the application token and copy the endpoint

1. Open your database. On the **Overview** page find **API Endpoint** and copy the full URL. It looks like:
   `https://<DB-ID>-<REGION>.apps.astra.datastax.com`
2. In **Application Tokens** (or *Settings > Tokens*) create a token with the role **Database Administrator** (or a role that can create collections and read/write data).
3. Copy the token **immediately**: it starts with `AstraCS:` and is shown only once. (Do not use the *Client ID* or *Client Secret*.)

## 4. Put the two values in `.env`

```
ASTRA_DB_APPLICATION_TOKEN=AstraCS:xxxxxxxx...
ASTRA_DB_API_ENDPOINT=https://<DB-ID>-<REGION>.apps.astra.datastax.com
```

Optional: `ASTRA_DB_KEYSPACE` (only if you are not using the default keyspace) and `ASTRA_COLLECTION` (default `pdf_query_rag`).

Never commit `.env` to Git and never paste the token into the source code.

## 5. Check the values

```bash
python "PART 1 — Getting Started with AstraDB/task1_check_credentials.py"
```

This checks only the **format** of your settings (no network call). Task 2 makes the real connection.

## Quick reference

| Term | Meaning |
|------|---------|
| **Astra DB** | DataStax's serverless cloud database built on Apache Cassandra, with vector search |
| **Database** | One Astra DB instance (has an endpoint) |
| **Keyspace** | A namespace inside the database (`default_keyspace`) |
| **Collection** | Stores JSON documents and one vector per document (like a table for vectors) |
| **Application token** | Secret that authorizes the application, starts with `AstraCS:` |
| **API endpoint** | URL of the database's Data API |
