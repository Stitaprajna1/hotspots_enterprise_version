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


