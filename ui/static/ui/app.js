/*
 * ChessLens UI — shared utilities.
 *
 * LLM settings are stored in localStorage (chosen on the home page; the
 * available models are fetched live from the provider via /api/models/):
 *   chesslens_llm_provider  — provider id from config/llm_models.py (default "anthropic")
 *   chesslens_llm_model     — model slug; falls back to server default
 *   chesslens_llm_effort    — reasoning effort: "low" | "medium" | "high"
 *   <provider>_api_key      — API key override, e.g. openai_api_key
 */

window.ChessLens = {

    getLLMProvider() {
        return localStorage.getItem('chesslens_llm_provider') || 'anthropic';
    },

    getLLMModel() {
        return localStorage.getItem('chesslens_llm_model') || '';
    },

    getLLMEffort() {
        return localStorage.getItem('chesslens_llm_effort') || '';
    },

    // Return the stored API key for the given (or currently selected) provider.
    getApiKey(provider) {
        provider = provider || this.getLLMProvider();
        return localStorage.getItem(`${provider}_api_key`) || '';
    },

    // Header carrying the stored key for a provider; empty if none is stored.
    keyHeader(provider) {
        const key = this.getApiKey(provider);
        return key ? { [`X-${provider}-Key`]: key } : {};
    },

    apiHeaders(extra) {
        const headers = { 'Content-Type': 'application/json', ...extra };
        const provider = this.getLLMProvider();
        const model    = this.getLLMModel();

        headers['X-LLM-Provider'] = provider;
        if (model) headers['X-LLM-Model'] = model;

        const effort = this.getLLMEffort();
        if (effort) headers['X-LLM-Reasoning'] = effort;

        return { ...headers, ...this.keyHeader(provider) };
    },

    async populateEngineSelect(selectId) {
        const select = document.getElementById(selectId);
        if (!select) return;
        try {
            const resp = await fetch('/api/engines/');
            if (!resp.ok) throw new Error('engines request failed');
            const data = await resp.json();
            const engines = data.engines || [];
            if (engines.length === 0) {
                select.innerHTML = '<option value="">No engine discovered</option>';
                select.disabled = true;
                return;
            }
            select.innerHTML = '';
            for (const e of engines) {
                const opt = document.createElement('option');
                opt.value = e.id;
                opt.textContent = e.name;
                if (e.id === data.default_id) opt.selected = true;
                select.appendChild(opt);
            }
        } catch (err) {
            select.innerHTML = '<option value="">(engine list unavailable)</option>';
            select.disabled = true;
        }
    },
};
