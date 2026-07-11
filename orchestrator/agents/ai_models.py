from langchain_openai import AzureChatOpenAI


llm = AzureChatOpenAI(
    azure_endpoint="https://apim-foundry-prod-ltts.azure-api.net/gpt5-mini/deployments/gpt-5-mini/chat/completions?api-version=2024-12-01-preview",
    api_version="2024-12-01-preview",
    azure_deployment="gpt-5-mini",
    api_key="1b8b9201ff2c4c2d91ef88c13b61ef32"
)
# print(llm1.invoke("how does parrot talk?"))

codex_llm = AzureChatOpenAI(
    azure_endpoint="https://apim-foundry-prod-ltts.azure-api.net/codex/responses?api-version=2025-03-01-preview",
    api_version="2025-03-01-preview",
    azure_deployment="gpt-5.3-codex",
    api_key="1b8b9201ff2c4c2d91ef88c13b61ef32"
)

mini_llm = AzureChatOpenAI(
    azure_endpoint="https://apim-foundry-prod-ltts.azure-api.net/gpt5-mini/deployments/gpt-5-mini/chat/completions?api-version=2024-12-01-preview",
    api_version="2024-12-01-preview",
    azure_deployment="gpt-5-mini",
    api_key="1b8b9201ff2c4c2d91ef88c13b61ef32"
)

gpt52_llm = AzureChatOpenAI(
    azure_endpoint="https://apim-foundry-prod-ltts.azure-api.net/gpt52/deployments/gpt-5.2/chat/completions?api-version=2024-12-01-preview",
    api_version="2024-12-01-preview",
    azure_deployment="gpt-5.2",
    api_key="1b8b9201ff2c4c2d91ef88c13b61ef32"
)

gpt54_text_llm = AzureChatOpenAI(
    azure_endpoint="https://apim-foundry-prod-ltts.azure-api.net/gpt54/deployments/gpt-5.4/chat/completions?api-version=2024-12-01-preview",
    api_version="2024-12-01-preview",
    azure_deployment="gpt-5.4",
    api_key="1b8b9201ff2c4c2d91ef88c13b61ef32"
)

gpt54_vision_web_llm = AzureChatOpenAI(
    azure_endpoint="https://apim-foundry-prod-ltts.azure-api.net/gpt54/deployments/gpt-5.4/chat/completions?api-version=2024-12-01-preview",
    api_version="2024-12-01-preview",
    azure_deployment="gpt-5.4",
    api_key="1b8b9201ff2c4c2d91ef88c13b61ef32"
)

gpt54_vision_local_llm = AzureChatOpenAI(
    azure_endpoint="https://apim-foundry-prod-ltts.azure-api.net/gpt54/deployments/gpt-5.4/chat/completions?api-version=2024-12-01-preview",
    api_version="2024-12-01-preview",
    azure_deployment="gpt-5.4",
    api_key="1b8b9201ff2c4c2d91ef88c13b61ef32"
)

gpt54_translation_llm = AzureChatOpenAI(
    azure_endpoint="https://apim-foundry-prod-ltts.azure-api.net/gpt54/deployments/gpt-5.4/chat/completions?api-version=2024-12-01-preview",
    api_version="2024-12-01-preview",
    azure_deployment="gpt-5.4",
    api_key="1b8b9201ff2c4c2d91ef88c13b61ef32"
)

gpt54_ocr_llm = AzureChatOpenAI(
    azure_endpoint="https://apim-foundry-prod-ltts.azure-api.net/gpt54/deployments/gpt-5.4/chat/completions?api-version=2024-12-01-preview",
    api_version="2024-12-01-preview",
    azure_deployment="gpt-5.4",
    api_key="1b8b9201ff2c4c2d91ef88c13b61ef32"
)



