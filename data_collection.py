# data_collection.py
import os
import json
import time
import pandas as pd
from datetime import datetime, timedelta
from config import *
import requests

# Twitter using tweepy (v2)
def collect_twitter(query="#example -is:retweet", days=365, max_results=100):
    import tweepy
    client = tweepy.Client(bearer_token=TWITTER_BEARER_TOKEN, wait_on_rate_limit=True)
    end_time = datetime.utcnow()
    start_time = end_time - timedelta(days=days)
    tweets = []
    next_token = None
    while True:
        try:
            resp = client.search_recent_tweets(query=query,
                                              start_time=start_time.isoformat("T")+"Z",
                                              end_time=end_time.isoformat("T")+"Z",
                                              max_results=100,
                                              next_token=next_token,
                                              tweet_fields=["created_at","lang","public_metrics","author_id","text"])
        except Exception as e:
            print("Twitter error:", e)
            break
        if not resp or not resp.data:
            break
        for t in resp.data:
            tweets.append({
                "source": "twitter",
                "id": t.id,
                "text": t.text,
                "created_at": t.created_at.isoformat(),
                "lang": t.lang,
                "retweet_count": t.public_metrics.get("retweet_count",0),
                "reply_count": t.public_metrics.get("reply_count",0),
                "like_count": t.public_metrics.get("like_count",0),
                "quote_count": t.public_metrics.get("quote_count",0),
            })
        meta = resp.meta
        next_token = meta.get("next_token")
        if not next_token:
            break
        time.sleep(1)
    os.makedirs(DATA_DIR, exist_ok=True)
    pd.DataFrame(tweets).to_csv(os.path.join(DATA_DIR, "twitter.csv"), index=False)
    print(f"Twitter: saved {len(tweets)} rows")
    return tweets

# Reddit using PRAW
def collect_reddit(subreddits=["news","technology"], limit=500):
    import praw
    reddit = praw.Reddit(client_id=REDDIT_CLIENT_ID,
                         client_secret=REDDIT_CLIENT_SECRET,
                         user_agent=REDDIT_USER_AGENT)
    rows = []
    for sub in subreddits:
        subreddit = reddit.subreddit(sub)
        for submission in subreddit.hot(limit=limit):
            rows.append({
                "source": "reddit",
                "id": submission.id,
                "title": submission.title,
                "text": submission.selftext or "",
                "created_utc": datetime.utcfromtimestamp(submission.created_utc).isoformat(),
                "score": submission.score,
                "num_comments": submission.num_comments,
                "subreddit": sub
            })
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "reddit.csv"), index=False)
    print(f"Reddit: saved {len(rows)} rows")
    return rows

# YouTube comments using google-api-python-client
def collect_youtube(video_ids, max_results=100):
    from googleapiclient.discovery import build
    youtube = build('youtube', 'v3', developerKey=YOUTUBE_API_KEY)
    rows = []
    for vid in video_ids:
        try:
            request = youtube.commentThreads().list(part="snippet", videoId=vid, maxResults=100, textFormat="plainText")
            response = request.execute()
            for item in response.get("items", []):
                s = item["snippet"]["topLevelComment"]["snippet"]
                rows.append({
                    "source": "youtube",
                    "id": s.get("authorChannelId", {}).get("value", "") + "_" + vid,
                    "text": s.get("textDisplay",""),
                    "author": s.get("authorDisplayName",""),
                    "publishedAt": s.get("publishedAt"),
                    "likeCount": s.get("likeCount",0),
                    "videoId": vid
                })
        except Exception as e:
            print("YT error for", vid, e)
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "youtube.csv"), index=False)
    print(f"YouTube: saved {len(rows)} rows")
    return rows

# Placeholder for Facebook / Instagram - requires Graph API and permission scopes
def collect_facebook_placeholder():
    print("Facebook/Instagram collection requires Graph API setup. Use manual exports or Graph API calls.")

if __name__ == "__main__":
    # Example usage
    os.makedirs(DATA_DIR, exist_ok=True)
    collect_twitter(query="machine learning OR AI -is:retweet", days=365)
    collect_reddit(subreddits=["MachineLearning","datascience"], limit=300)
    # supply a few video IDs you want comments for:
    collect_youtube(video_ids=["dQw4w9WgXcQ"])  # example placeholder
