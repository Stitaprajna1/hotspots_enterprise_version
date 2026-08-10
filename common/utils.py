import boto3
from dotenv import load_dotenv
import os
from botocore.config import Config
from common.logger import get_logger
import io
import pandas as pd

logger = get_logger('ml_service')

AWS_BUCKET_RECOMMENDATION_ENGINE_DATA = os.getenv('AWS_BUCKET_RECOMMENDATION_ENGINE_DATA')
AWS_REGION = os.getenv('AWS_REGION')
congif = Config(signature_version='s3v4')
s3 = boto3.client('s3', region=AWS_REGION, config=congif)
load_dotenv()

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


def download_file_from_s3(scr_file_path, dest_file_path, bucket=None):
    s3_bucket = bucket if bucket else AWS_BUCKET_RECOMMENDATION_ENGINE_DATA
    s3.download_file(s3_bucket, scr_file_path, dest_file_path)
    
def inmemory_download_s3(key, sheet_name=None, bucket=None):
    s3_bucket = bucket if bucket else AWS_BUCKET_RECOMMENDATION_ENGINE_DATA
    response = s3.get_object(Bucket=s3_bucket, Key=key)
    file_content = response['Body'].read()
    _, ext = os.path.splitext(key)

    if ext == '.csv':
        data = pd.read_csv(file_content)
        return data
    else:
        logger.error('No other file type is supported other than CSV. Please upload a CSV file')