from pydantic import SecretStr
from pydantic_settings import BaseSettings


class BedrockSettings(BaseSettings):
    embedding_model: str = "amazon.titan-embed-text-v2:0"
    llm_model_id: str = "amazon.nova-micro-v1:0"
    llm_inference_profile_arn: str = "arn:aws:bedrock:eu-west-1:116981790801:inference-profile/eu.amazon.nova-2-lite-v1:0"
    dimensions: int = 1024


class MeilisearchSettings(BaseSettings):
    """Configuration settings for Meilisearch."""

    meli_master_key: SecretStr
    meili_url: str = "https://edge.meilisearch.com"
    index_name: str = "semantic_topic"


class DynamoDBSettings(BaseSettings):
    """Configuration settings for DynamoDB."""

    canonical_tags_table: str
