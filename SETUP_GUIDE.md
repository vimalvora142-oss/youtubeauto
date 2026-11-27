# Step-by-Step Setup Guide (Keys & Google Sheet)

Aa badha steps tamne **ek j vaar** karvana chhe. Pachi tamaru PC bandh hoy to pan automation 24/7 chalse.

## Step 1: Empty Google Sheet Banavo
1. [Google Sheets](https://sheets.google.com) par jao ane ek **Blank Spreadsheet** banavo (naam: `YT Shorts Automation`).
2. Browser URL mathi **Sheet ID** copy karo:
   `https://docs.google.com/spreadsheets/d/` **`<AA_VACHHE_NO_ID>`** `/edit`
   Example: `1AbCDefGhIjKlMnOpQrStUvWxYz` — aa tamaro `GOOGLE_SHEET_ID` chhe.
   *(Sheet khali j rakhjo — script pehli vaar run thase etle automatic `Config`, `Used_Videos`, ane `Logs` tabs banavi dese!)*

## Step 2: Google Cloud Project + Service Account JSON (Sheet Mate)
1. [Google Cloud Console](https://console.cloud.google.com) par jao ane **New Project** banavo (naam: `yt-shorts-bot`).
2. **APIs & Services -> Library** ma jai ne aa **3 APIs Enable** karo:
   - `Google Sheets API`
   - `Google Drive API`
   - `YouTube Data API v3`
3. **APIs & Services -> Credentials -> Create Credentials -> Service Account**:
   - Naam aapo: `sheets-bot` -> Create & Continue -> Done.
   - E Service Account par click karo -> **Keys** tab -> **Add Key -> Create new key -> JSON** -> file download thase.
   - E downloaded JSON file mathi `client_email` (je `...@...iam.gserviceaccount.com` jevu hase) copy karo.
4. **Tamari Google Sheet open karo -> Share button -> e `client_email` paste karo -> Role `Editor` select karo -> Send.**
5. E JSON file no pooro content (text) tamaro `GOOGLE_SERVICE_ACCOUNT_JSON` chhe.

## Step 3: YouTube Auto-Upload OAuth Keys
1. Google Cloud Console -> **APIs & Services -> OAuth consent screen**:
   - User Type: **External** -> Create.
   - App name, email bharo -> Save and Continue.
   - **Test users** ma tamaru YouTube channel nu Gmail address add karo.
2. **APIs & Services -> Credentials -> Create Credentials -> OAuth client ID**:
   - Application type: **Desktop app** -> Create -> **Download JSON** (`client_secret_xxx.json`).
3. Aa command run karo (ek j vaar PC par):
   ```powershell
   cd C:\Users\Vimal\yt-shorts-automation
   pip install google-auth-oauthlib
   python scripts/get_youtube_token.py path\to\client_secret.json
   ```
   Browser khulse — tamari YouTube channel vala Google account thi login karine **Allow** karo.
   Terminal ma tamne **3 values** malse:
   - `YOUTUBE_CLIENT_ID`
   - `YOUTUBE_CLIENT_SECRET`
   - `YOUTUBE_REFRESH_TOKEN`

## Step 4: Gemini API Key (Free Tier Available)
1. [Google AI Studio](https://aistudio.google.com/apikey) par jao.
2. **Create API Key** par click karo -> copy karo -> aa tamari `GEMINI_API_KEY` chhe.

## Step 5 (Optional pan Best Memes Mate): GIPHY API Key
1. [GIPHY Developers](https://developers.giphy.com/dashboard/) par free account banavi **Create an API Key** -> `GIPHY_API_KEY`.
   *(Na aapo to pan code ma built-in reaction meme stickers & funny SFX automatic generate thay j chhe!)*

## Step 6: PC Bandh Hoy Tyare Run Karva Mate (GitHub Actions - Free)
1. [GitHub](https://github.com) par ek **Private Repository** banavo (naam: `yt-shorts-automation`).
2. Aa `C:\Users\Vimal\yt-shorts-automation` folder GitHub par push karo.
3. GitHub Repo -> **Settings -> Secrets and variables -> Actions -> New repository secret** ma upar ni keys add karo:
   - `GOOGLE_SHEET_ID`
   - `GOOGLE_SERVICE_ACCOUNT_JSON`
   - `GEMINI_API_KEY`
   - `YOUTUBE_CLIENT_ID`
   - `YOUTUBE_CLIENT_SECRET`
   - `YOUTUBE_REFRESH_TOKEN`
   - (Optional) `GIPHY_API_KEY`
4. **Actions** tab ma jai ne **Enable workflows** karo. Bas! Have tamaru PC bandh hoy to pan roj automatic 2 vaar Shorts bani ne upload thase!
