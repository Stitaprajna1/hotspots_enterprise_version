import boto3
from dotenv import load_dotenv
import os
from botocore.config import Config
from common.logger import get_logger
import io
import pandas as pd
import psycopg
import json
from concurrent.futures import ThreadPoolExecutor
import torch

logger = get_logger('ml_service')
load_dotenv()

AWS_BUCKET_RECOMMENDATION_ENGINE_DATA = os.getenv('AWS_BUCKET_RECOMMENDATION_ENGINE_DATA')
AWS_BUCKER_FOR_ML_MODELS = os.getenv('AWS_BUCKET_FOR_ML_MODELS')
AWS_REGION = os.getenv('AWS_REGION')
AWS_SECRETS_ID = os.getenv('AWS_SECRETS_ID')
congif = Config(signature_version='s3v4')
s3 = boto3.client('s3', region_name=AWS_REGION, config=congif)


def download_file_from_s3(scr_file_path, dest_file_path, bucket=None):
    s3_bucket = bucket if bucket else AWS_BUCKET_RECOMMENDATION_ENGINE_DATA
    s3.download_file(s3_bucket, scr_file_path, dest_file_path)

def get_all_files_from_s3_bucket(bucket=AWS_BUCKET_RECOMMENDATION_ENGINE_DATA):
    response = s3.list_objects_v2(Bucket=bucket)
    logger.info('Sucessfully Connected to s3 and loaded files in bucket')
    # print(response)
    all_files_in_bucket = []

    for obj in response.get('Contents', []):
        key = obj['Key']
        all_files_in_bucket.append(key)
    return all_files_in_bucket

def inmemory_download_s3(key, sheet_name=None, bucket=None):
    s3_bucket = bucket if bucket else AWS_BUCKET_RECOMMENDATION_ENGINE_DATA
    response = s3.get_object(Bucket=s3_bucket, Key=key)
    file_content = io.BytesIO(response['Body'].read())
    _, ext = os.path.splitext(key)

    if ext == '.csv':
        data = pd.read_csv(file_content)
        logger.info('Successfully loaded CSV file from s3')
        return data
    else:
        logger.error('No other file type is supported other than CSV. Please upload a CSV file')


def safe_read_csv(file_content):
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    for enc in encodings:
        try:
            df = pd.read_csv(
                io.BytesIO(file_content),
                encoding=enc,
                engine='python',
                on_bad_lines='skip',
                dtype=str,
                quoting=3
            )

            logger.info('CSV file read sucessfully')
            return df
        
        except Exception:
            logger.exception('CSV parsing failed')
            continue

    logger.warning('CSV unreadable, returning empty dataframe')
    return pd.DataFrame()

def get_secrets_postgres():
    client = boto3.client('secretsmanager')

    response = client.get_secret_values(
        SecretId=AWS_SECRETS_ID
    )
    secret = json.loads(response['SecretString'])
    return secret

def connect_to_rds():
    
    secret = get_secrets_postgres()
    connection = psycopg.connect(
        host=secret['host'],
        port=secret['port'],
        dbname=secret['dbname'],
        user=secret['username'],
        password=secret['password']
    )
    return connection

def load_data_from_s3():
    keys = [
        'user_rating_matrix_df.csv',
        'user_data.csv',
        'item_data.csv'
    ]

    with ThreadPoolExecutor(max_workers=len(keys)) as executor:
        df, user_metadata, item_metadata = executor.map(
            inmemory_download_s3,
            keys)
        
    return df, user_metadata, item_metadata

def save_pt_model_to_s3(model, model_path, bucket=AWS_BUCKER_FOR_ML_MODELS):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)

    s3.upload_fileobj(
        buffer,
        bucket,
        model_path
    )
    
def load_pytorch_model_from_s3(model, model_key, bucket=AWS_BUCKER_FOR_ML_MODELS):
    response = s3.get_object(
        Bucket=bucket,
        Key=model_key
    )

    model_content = io.BytesIO(response['Body'].read())
    model_state_dict = torch.load(model_content, map_location='cpu')
    model.load_state_dict(model_state_dict)
    model.eval()
    return model

    