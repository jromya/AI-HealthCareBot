import pymongo
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError

def verify_mongodb_connection():
    print("🚀 Starting MongoDB Connection Test for AI Healthcare Bot...")
    
    # 1. Local Check (Default port 27017)
    local_uri = "mongodb://localhost:27017/AI_HealthCare_DB"
    client = pymongo.MongoClient(local_uri, serverSelectionTimeoutMS=5000)
    
    try:
        # The ismaster command is cheap and does not require auth.
        client.admin.command('ismaster')
        print("✅ SUCCESS: Successfully connected to LOCAL MongoDB server.")
        print(f"📦 Database 'AI_HealthCare_DB' is ready to store medical records.")
        return True
    except (ConnectionFailure, ServerSelectionTimeoutError):
        print("❌ FAIL: No local MongoDB server detected on 27017.")
        print("\n🛠️ TRoubleshooting Steps:")
        print("1. Ensure MongoDB Compass or the MongoDB Service is running.")
        print("2. If you want to use MongoDB Cloud (Atlas), please update 'settings.py' with your Atlas connection string.")
        print("3. Alternatively, keep using the 'SQLite' fallback in settings.py.")
        return False

if __name__ == "__main__":
    verify_mongodb_connection()
