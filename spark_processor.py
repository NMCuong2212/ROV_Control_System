from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

# Khởi tạo Spark với các gói cần thiết cho Kafka và MinIO (S3)
spark = SparkSession.builder \
    .appName("YouTubeAnalysis") \
    .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.1,org.apache.hadoop:hadoop-aws:3.3.4,com.amazonaws:aws-java-sdk-bundle:1.12.262") \
    .config("spark.hadoop.fs.s3a.endpoint", "http://127.0.0.1:9000") \
    .config("spark.hadoop.fs.s3a.access.key", "minioadmin") \
    .config("spark.hadoop.fs.s3a.secret.key", "minioadmin123") \
    .config("spark.hadoop.fs.s3a.path.style.access", "true") \
    .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem") \
    .getOrCreate()

# Định nghĩa Schema cho dữ liệu YouTube
schema = StructType([
    StructField("video_id", StringType(), True),
    StructField("title", StringType(), True),
    StructField("channel_title", StringType(), True),
    StructField("views", IntegerType(), True),
    StructField("likes", IntegerType(), True)
])

# 1. Đọc luồng từ Kafka
df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "127.0.0.1:9094") \
    .option("subscribe", "youtube-topic") \
    .option("startingOffsets", "earliest") \
    .load()

# 2. Làm sạch và biến đổi dữ liệu
# Giải mã cột 'value' từ Kafka (dạng binary) sang JSON và áp Schema
processed_df = df.selectExpr("CAST(value AS STRING)") \
    .select(from_json(col("value"), schema).alias("data")) \
    .select("data.*") \
    .filter(col("video_id").isNotNull()) # Loại bỏ dữ liệu rác

# 3. Ghi luồng dữ liệu xuống MinIO dưới dạng Parquet
query = processed_df.writeStream \
    .format("parquet") \
    .option("path", "s3a://stream-data/youtube_output") \
    .option("checkpointLocation", "s3a://stream-data/checkpoints") \
    .trigger(processingTime='5 seconds') \
    .outputMode("append") \
    .start()

query.awaitTermination()