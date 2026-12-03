# L1-03: 7 PM Market, Jobs & Tech Content Pipeline (n8n + Groq LLM)

## Overview
An automated daily **7:00 PM** n8n workflow that reads pending content ideas from **Google Sheets**, generates platform-tailored posts using **Groq's free LLM API (`llama-3.1-8b-instant`)**, publishes to **Telegram** and **LinkedIn**, and marks the sheet row as `posted` to prevent duplicates.

## Workflow Architecture
```
[Schedule Trigger: 7:00 PM Daily]
        │
        ▼
[Google Sheets: Read rows where status = "pending"]
        │
        ▼
[Code Node: Pick 1st pending idea]
        │
        ▼
[HTTP Request -> Groq API: Generate JSON (LinkedIn, Telegram, Instagram)]
        │
        ▼
[Code Node: Parse & format output]
        ├──► [Post to Telegram] ──► [Google Sheets: Mark row "posted"]
        └──► [Post to LinkedIn]
```

## Step-by-Step Setup (100% Free)
1. **Run n8n (Docker):**
   ```powershell
   docker run -it --rm -p 5678:5678 -v n8n_data:/home/node/.n8n n8nio/n8n
   ```
   Open `http://localhost:5678` in your browser.
2. **Import Workflow:** Click **⋮ → Import from File** and select [`workflow.json`](./workflow.json).
3. **Get Free Groq API Key:**
   - Sign up at `console.groq.com` → **API Keys** → **Create API Key**.
   - In n8n, open **Generate Content (Groq LLM)** → **Header Auth** → Name: `Authorization`, Value: `Bearer YOUR_GROQ_API_KEY`.
4. **Google Sheet Setup:**
   - Create a Google Sheet with columns: `topic`, `niche`, `tone`, `status`, `posted_at`.
   - Add a few rows with `status` = `pending`.
   - Connect your Google account in the two Google Sheets nodes and paste your Sheet ID.
5. **Telegram / LinkedIn:**
   - **Telegram:** Message `@BotFather` on Telegram → `/newbot` → paste the bot token into the **Post to Telegram** node + your `chatId`.
   - **LinkedIn:** Connect your LinkedIn OAuth2 credential in the **Post to LinkedIn** node (or disable it if you only want to demo Telegram).
