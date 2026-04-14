from functools import lru_cache

import boto3
from langchain_community.vectorstores import Meilisearch
from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
from meilisearch import Client as MeiliClient

from src.settings import BedrockSettings, DynamoDBSettings, MeilisearchSettings


@lru_cache(maxsize=1)
def get_dynamodb_table():
    """Get or create DynamoDB table resource (cached)."""
    dynamodb_settings = get_dynamodb_settings()
    dynamodb = boto3.resource("dynamodb")
    return dynamodb.Table(dynamodb_settings.canonical_tags_table)  # pyright: ignore[reportAttributeAccessIssue]


def get_bedrock_settings() -> BedrockSettings:
    return BedrockSettings()


@lru_cache(maxsize=1)
def get_meili_settings() -> MeilisearchSettings:
    """Get or create Meilisearch settings (cached)."""
    return MeilisearchSettings()  # pyright: ignore[reportCallIssue]


@lru_cache(maxsize=1)
def get_dynamodb_settings() -> DynamoDBSettings:
    """Get or create DynamoDB settings (cached)."""
    return DynamoDBSettings()  # pyright: ignore[reportCallIssue]


@lru_cache(maxsize=1)
def get_meili_client() -> MeiliClient:
    """Get or create Meilisearch client (cached)."""
    meili_settings = get_meili_settings()
    return MeiliClient(
        meili_settings.meili_url,
        meili_settings.meli_master_key.get_secret_value(),
    )


@lru_cache(maxsize=1)
def get_chat_model() -> ChatBedrockConverse:
    bedrock_settings = get_bedrock_settings()
    return ChatBedrockConverse(
        model_id=bedrock_settings.llm_inference_profile_arn, provider="amazon"
    )


@lru_cache(maxsize=1)
def get_vector_store() -> Meilisearch:
    """Get or create Meilisearch vector store (cached).

    This creates the vector store once with embedders config.
    The embedders will be set only on first initialization.
    """
    meili_settings = get_meili_settings()
    meili_client = get_meili_client()
    embeddings = get_embeddings()
    bedrock_settings = get_bedrock_settings()

    embedders = {
        bedrock_settings.embedding_model: {
            "source": "userProvided",
            "dimensions": bedrock_settings.dimensions,
        },
    }

    return Meilisearch(
        client=meili_client,
        index_name=meili_settings.index_name,
        embedding=embeddings,
        embedders=embedders,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> BedrockEmbeddings:
    bedrock_settings = BedrockSettings()
    return BedrockEmbeddings(model_id=bedrock_settings.embedding_model)
