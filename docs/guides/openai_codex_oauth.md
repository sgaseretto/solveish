# OpenAI Codex OAuth

Dialeng can use an OpenAI Codex subscription for prompt cells. This is separate
from the public OpenAI Platform API and does not use `OPENAI_API_KEY`.

## Connect

1. Start Dialeng and open Settings.
2. Expand **OpenAI Codex** and select **Connect OpenAI**.
3. Complete authorization in the opened browser tab.
4. Return to Dialeng. The provider selector updates without a server restart.

Dialeng normally receives the redirect on `http://localhost:1455/auth/callback`.
If that port is unavailable, paste the final redirect URL or `code#state` into
the prompt shown by Dialeng.

Credentials are stored in `~/.dialeng/auth.json` with private file permissions.
Select **Disconnect** to remove stored OpenAI credentials.

## Explicit Environment Token

For a managed local environment, set:

```bash
export DIALENG_OPENAI_CODEX_ACCESS_TOKEN="..."
uv run dialeng .
```

The token must be a Codex-compatible JWT containing a ChatGPT account ID.
Environment credentials take precedence, are not written to disk, and cannot be
refreshed by Dialeng.

## Notebook Selection

Choose **OpenAI Codex** in the provider selector. Dialeng fetches the models
available to your connected account on startup and when you connect. The
toolbar shows **Loading Codex models…** during the initial lookup.

Dialeng keeps a saved notebook model if the account offers it. Otherwise it
uses the project default if available, then the first model in Codex preference
order. New notebooks follow the same rule starting with the project default.
You can change the current notebook's model in the toolbar or set a project
preference under **Settings → OpenAI Codex Model**. The **account** badge means
Dialeng is using an available model in place of the saved preference. This
automatic choice leaves the project configuration intact. Saving the notebook
records its current selection.

Opening Settings or running a Codex Prompt checks for updates after 15 minutes.
If discovery fails, Dialeng keeps the last list for this account, or uses the
project list if no lookup has succeeded. Those project models may be unavailable
to your account. Open Settings again after a minute to retry.

If authentication expires, Dialeng preserves the notebook selection and prior
prompt output. Reconnect or choose another authenticated provider before rerun.
If the server rejects a stored refresh token, open **Settings → OpenAI Codex →
Connect OpenAI**. A temporary service error can be retried without signing in.
