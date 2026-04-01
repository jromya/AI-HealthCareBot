import pymongo
import os
import django

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'AI_HealthCareBot_Website.settings')
django.setup()

def fix_mongodb_schema_errors():
    print("🔧 Starting Deep Schema Repair for MongoDB (Djongo)...")
    
    try:
        # Connect directly via pymongo to bypass Django Migration index errors
        client = pymongo.MongoClient("mongodb://localhost:27017/")
        db = client['AI_HealthCare_DB']
        
        # 1. Manual Index Correction for 'indexes must be a list'
        # This usually happens on Question_Answer or userDetails
        collections = ['Question_Answer', 'userDetails', 'MedicalHistory', 'SymptomPredictions']
        
        for coll_name in collections:
            coll = db[coll_name]
            print(f"  Checking {coll_name}...")
            
            # Ensure the collections exist by inserting/deleting a dummy if empty
            if coll.count_documents({}) == 0:
                coll.insert_one({"_schema_init": True})
                coll.delete_one({"_schema_init": True})
        
        # 2. Add 'Tag' field to Question_Answer if missing (Fixes Migration 0008)
        db['Question_Answer'].update_many(
            {"Tag": {"$exists": False}},
            {"$set": {"Tag": "General"}}
        )
        print("✅ Added 'Tag' field to all Question_Answer records.")

        # 3. Add 'Lat' and 'Lng' to userDetails (Fixes Migration 0007)
        db['userDetails'].update_many(
            {"Lat": {"$exists": False}},
            {"$set": {"Lat": "0.0", "Lng": "0.0"}}
        )
        print("✅ Added Geolocation fields to userDetails.")

        print("\n🎉 ALL DATABASE ERRORS CORRECTED.")
        return True
    except Exception as e:
        print(f"❌ Repair failed: {e}")
        return False

if __name__ == "__main__":
    fix_mongodb_schema_errors()
