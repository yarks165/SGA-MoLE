import tweepy
import pandas as pd
import requests
import os

# 设置 Twitter API 认证信息
consumer_key = 'GD97Ipv0HMnGOdFNIzSjsESi3'
consumer_secret = 'GLsVNqjcuaVdRy9batrykbUsFWlu79Xzit0MVPURZ3u1veNYlS'
access_token = '1894364066917093376-jR8EFMh35ADFYH7obv0wyM8jvOc0Q6'
access_token_secret = 'nxyQKrfLNvGFb70dmX6uvOhg3eiKiD08HHfeZVJjUzmAS'

# 认证
auth = tweepy.OAuth1UserHandler(consumer_key, consumer_secret, access_token, access_token_secret)
api = tweepy.API(auth)

# 读取 CSV 文件
df = pd.read_csv('dataset/Multi-Modal-Stance-Detection/Multi-modal-COVID-CQ/in-target/CQ/valid.csv')

# 创建本地目录来保存图片
image_dir = '/root/autodl-tmp/dataset/Multi-modal-COVID-CQ/images'
if not os.path.exists(image_dir):
    os.makedirs(image_dir)

# 补充 tweet_text 和 tweet_image
for index, row in df.iterrows():
    tweet_id = row['tweet_id']
    image_id = row['image_numero']
    try:
        # 获取推文信息
        tweet = api.get_status(tweet_id, tweet_mode='extended')
        
        # 补充 tweet_text
        df.at[index, 'tweet_text'] = tweet.full_text
        
        # 补充 tweet_image
        if 'media' in tweet.entities:
            media = tweet.entities['media'][0]
            if media['type'] == 'photo':
                image_url = media['media_url']
                # 下载图片
                image_response = requests.get(image_url)
                if image_response.status_code == 200:
                    # 保存图片到本地
                    image_filename = f"{tweet_id}_{image_id}.jpg"
                    image_path = os.path.join(image_dir, image_filename)
                    with open(image_path, 'wb') as image_file:
                        image_file.write(image_response.content)
                    # 设置 tweet_image 为本地路径
                    df.at[index, 'tweet_image'] = image_path
            elif media['type'] in ['animated_gif', 'video']:
                # 如果是 gif 或 video，获取第一帧
                image_url = media['media_url'] + ':small'
                # 下载图片
                image_response = requests.get(image_url)
                if image_response.status_code == 200:
                    # 保存图片到本地
                    image_filename = f"{tweet_id}_{image_id}.jpg"
                    image_path = os.path.join(image_dir, image_filename)
                    with open(image_path, 'wb') as image_file:
                        image_file.write(image_response.content)
                    # 设置 tweet_image 为本地路径
                    df.at[index, 'tweet_image'] = image_path
    except tweepy.TweepError as e:
        print(f"Error fetching tweet {tweet_id}: {e}")

# 保存更新后的 CSV 文件
df.to_csv('updated_file.csv', index=False)