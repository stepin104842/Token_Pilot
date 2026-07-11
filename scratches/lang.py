from langchain_openai import AzureChatOpenAI


llm = AzureChatOpenAI(
    azure_endpoint="https://apim-foundry-prod-ltts.azure-api.net/gpt5-mini/deployments/gpt-5-mini/chat/completions?api-version=2024-12-01-preview",
    api_version="2024-12-01-preview",
    deployment_name="gpt-5-mini",
    api_key="1b8b9201ff2c4c2d91ef88c13b61ef32"
)

response = llm.invoke("Hi")

print(response.content)

response = llm.invoke("I NEED TO CREATE A PROJECT")
print(response.content)
print(response.response_metadata)
