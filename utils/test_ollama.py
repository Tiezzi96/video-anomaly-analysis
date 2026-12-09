import ollama


def ask_model(model_name, prompt):
    """Invia un prompt al modello tramite Ollama e restituisce la risposta."""
    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
    )

    return response["message"]["content"]


# Prompt di test
prompt = """
Contesto:
Ingresso di un ospedale.

Descrizione:
Una persona entra portando una grande bandiera.

Valuta se rappresenta un'anomalia contestuale.
"""

# Esecuzione del test

print("Risposta di Qwen:")
print(ask_model("qwen3.5:9b", prompt))
