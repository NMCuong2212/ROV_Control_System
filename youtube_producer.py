import pandas as pd
from kafka import KafkaProducer
import json
import time

# Cấu hình kết nối - Sử dụng 127.0.0.1 để tránh lỗi phân giải trên WSL
producer = KafkaProducer(
    bootstrap_servers=['127.0.0.1:9094'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
    api_version=(2, 5, 0)
)

topic_name = 'youtube-topic'

def send_data():
    df = pd.read_csv('USvideos.csv')
    print("--- ĐANG ĐẨY DỮ LIỆU YOUTUBE VÀO KAFKA ---")
    
    for index, row in df.iterrows():
        # Chuyển mỗi dòng thành Dictionary
        data = row.to_dict()
        producer.send(topic_name, value=data)
        print(f"Đã gửi: {data['title'][:30]}...")
        time.sleep(0.1) # Nghỉ ngắn để giả lập dòng dữ liệu thực tế

if __name__ == "__main__":
    send_data()