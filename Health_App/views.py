from django.shortcuts import render, redirect
from .models import *
from .models import ImagePrediction  # explicit for CNN views
from django.contrib import messages
from django.contrib.sessions.models import Session
from django.db import connection

from django.http import JsonResponse, HttpResponse
from django.core.serializers.json import DjangoJSONEncoder
from django.core import serializers
from django.core.serializers import serialize
from django.views import View
from django.contrib.auth.hashers import make_password, check_password
from django.conf import settings

import re
import json
import os
import random
import pickle
import numpy as np

import nltk
from nltk.stem import WordNetLemmatizer

import validators

from .gui import chatbot_response, predict_disease_from_symptoms, check_emergency

import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense, Activation, Dropout
from tensorflow.keras.optimizers import Adam

# Base path for file references
APP_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =============================================
#  HOME & EXAMPLE
# =============================================

def Example(request):
	user_details_count = userDetails.objects.count()
	question_answer_count = Question_Answer.objects.count()
	return render(request,"Example.html",{'user_details_count':user_details_count,'question_answer_count':question_answer_count})


def Home(request):
	user_details_count = userDetails.objects.count()
	question_answer_count = Question_Answer.objects.count()
	return render(request,"Home.html",{'user_details_count':user_details_count,'question_answer_count':question_answer_count})


# =============================================
#  AUTHENTICATION
# =============================================

def Admin_Signup(request):
	if request.method == "POST":
		A_username = request.POST['aname']
		A_password = request.POST['apass']
		if AdminDetails.objects.filter(username=A_username).exists():
			messages.error(request, 'Username already exists. Try another.')
			return redirect('/signup/')
		else:
			# Hash the password before saving
			new_admin = AdminDetails(username=A_username, password=make_password(A_password))
			new_admin.save()
			messages.info(request, 'Admin Registration Successful! Please Log In.')
			return redirect('/Admin_Login/')
	else:
		return render(request, "Admin_Signup.html", {})

def Admin_Login(request):
	if request.method == "POST":
		A_username = request.POST['aname']
		A_password = request.POST['apass']
		try:
			ad = AdminDetails.objects.get(username=A_username)
			if check_password(A_password, ad.password):
				messages.info(request, 'Admin login is Successful')
				request.session['type_id'] = 'Admin'
				request.session['UserType'] = 'Admin'
				request.session['login'] = 'Yes'
				return redirect('/')
			else:
				messages.error(request, 'Error: wrong username/password')
				return render(request, 'Admin_Login.html', {})
		except AdminDetails.DoesNotExist:
			messages.error(request, 'Error: wrong username/password')
			return render(request, 'Admin_Login.html', {})
	else:
		return render(request, "Admin_Login.html", {})

def User_Login(request):
	if request.method == "POST":
		C_name = request.POST['aname']
		C_password = request.POST['apass']
		try:
			user = userDetails.objects.get(Username=C_name)
			if check_password(C_password, user.Password):
				messages.info(request, C_name + ' logged in')
				request.session['UserId'] = user.id
				request.session['type_id'] = 'User'
				request.session['UserType'] = C_name
				request.session['login'] = 'Yes'
				return redirect('/Dashboard/')
			else:
				messages.error(request, 'Incorrect password. Please try again.')
				return render(request, 'User_Login.html', {})
		except userDetails.DoesNotExist:
			messages.info(request, 'Username not found. Please Register.')
			return redirect('/User_Registeration/')
	else:
		return render(request,'User_Login.html',{})

def User_Registeration(request):
	if request.method == "POST":
		Name= request.POST['name']
		Age= request.POST['age']
		Phone= request.POST['phone']
		Email= request.POST['email']
		Address= request.POST['address']
		Username= request.POST['Username']
		Password= request.POST['Password']
		# Registration Validation
		if not Phone.isdigit() or len(Phone) != 10:
			messages.error(request, "Phone number must be exactly 10 digits.")
			return redirect('/User_Registeration/')
		
		# Basic email check
		if "@" not in Email or "." not in Email:
			messages.error(request, "Invalid email format.")
			return redirect('/User_Registeration/')

		if userDetails.objects.all().filter(Username=Username).exists():
			messages.info(request,"Username Taken")
			return redirect('/User_Registeration/')
		else:
			obj = userDetails(
				Name=Name,
				Age=Age,
				Phone=Phone,
				Email=Email,
				Address=Address,
				Username=Username,
				Password=make_password(Password)  # Hash before saving
			)
			obj.save()
			messages.info(request, Name + " Successfully Registered")
			return redirect('/User_Login/')
	else:
		return render(request,"User_Registeration.html",{})

def Change_Password(request):
	if request.method == "POST":
		Userid = request.session['UserId']
		newpass = request.POST['newpass']
		cpass = request.POST['cpass']
		if newpass != cpass:
			messages.info(request,"Passwords don't match")
			return redirect('/Change_Password/')
		else:
			# Hash the new password before saving
			userDetails.objects.filter(id=Userid).update(Password=make_password(newpass))
			messages.info(request,"Password Changed Successfully")
			return redirect('/Change_Password/')
	else:
		Userid = request.session['UserId']
		details = userDetails.objects.filter(id=Userid)
		return render(request,"Change_Password.html",{'details':details})


def View_Users(request):
    details = userDetails.objects.all()
    return render(request,"view_user.html",{'details':details})


# =============================================
#  Q&A MANAGEMENT
# =============================================

def Manage_Question(request):
	details = Question_Answer.objects.all()
	return render(request,"Manage_Question.html",{'details':details})


def Add_Question(request):
    if request.method == 'POST':
        tag = request.POST.get("tag")
        questions = [q.strip() for q in request.POST.get("question", "").split(",")]
        answer = request.POST.get("answer", "").strip()
        keywords = [kw.strip() for kw in request.POST.get("keywords", "").split(",")]

        existing_intent = Question_Answer.objects.filter(Tag=tag).first()

        if existing_intent:
            existing_intent.Question = existing_intent.Question + ", ".join(questions)
            existing_intent.Answer = existing_intent.Answer + ", " + answer
            existing_keywords = existing_intent.Keywords.split(",")
            existing_keywords.extend(keywords)
            existing_intent.Keywords = ",".join(existing_keywords)
            existing_intent.save()
        else:
            obj = Question_Answer(Question=", ".join(questions), Answer=answer, Keywords=",".join(keywords), Tag=tag)
            obj.save()

        # Update intents.json
        intents = []
        intents_file_path = os.path.join(APP_BASE_DIR, 'intents.json')

        try:
            with open(intents_file_path, "r") as file:
                data = json.load(file)
                intents = data.get("intents", [])
        except FileNotFoundError:
            pass

        existing_json_intent = next((intent for intent in intents if intent["tag"] == tag), None)

        if existing_json_intent:
            existing_json_intent["patterns"].extend(questions + keywords)
            existing_json_intent["responses"].extend([resp.strip() for resp in answer.split(",")])
        else:
            intent = {
                "tag": tag,
                "patterns": questions + keywords,
                "responses": [resp.strip() for resp in answer.split(",")],
            }
            intents.append(intent)

        data = {"intents": intents}
        with open(intents_file_path, "w") as file:
            json.dump(data, file, indent=4)

        return redirect('Manage_Question')
    else:
        return render(request, "Add_Question.html", {})


def Update_Question(request):
    if request.method == "POST":
        q_id = request.POST.get('viewid')
        question = request.POST.get('question')
        answer = request.POST.get('answer')
        keywords = request.POST.get('keywords')
        Question_Answer.objects.filter(id=q_id).update(Question=question, Answer=answer, Keywords=keywords)
        messages.info(request, "Information Updated")
    return redirect('/Manage_Question/')


def Delete_Question(request, id):
    intent_to_delete = Question_Answer.objects.filter(id=id).first()

    if intent_to_delete:
        tag_to_delete = intent_to_delete.Tag
        intent_to_delete.delete()

        intents = []
        intents_file_path = os.path.join(APP_BASE_DIR, 'intents.json')

        try:
            with open(intents_file_path, "r") as file:
                data = json.load(file)
                intents = data.get("intents", [])
        except FileNotFoundError:
            pass

        intents = [intent for intent in intents if intent["tag"] != tag_to_delete]
        data = {"intents": intents}

        with open(intents_file_path, "w") as file:
            json.dump(data, file, indent=4)

    return redirect('Manage_Question')


# =============================================
#  NEARBY HOSPITALS & MAPS
# =============================================

def U_NearbyHospitals(request):
	if request.method == "POST":
		userId = request.session['UserId']
		lat = request.POST['text1']
		lang = request.POST['text2']
		userDetails.objects.filter(id = userId).update(Lat=lat,Lng=lang)
		
		try:
			from googleplaces import GooglePlaces, types, lang as glang
			# API key is read from settings (set GOOGLE_PLACES_API_KEY env var in production)
			google_places = GooglePlaces(settings.GOOGLE_PLACES_API_KEY)
			query_result = google_places.nearby_search(
				lat_lng ={'lat': lat, 'lng': lang},
				radius = 5000,types =[types.TYPE_HOSPITAL])
			if query_result.has_attributions:
				print (query_result.html_attributions)
			for place in query_result.places:
				place.get_details()
				h_name = place.name
				REPLACE_APS = re.compile(r"[\\']")
				h_name = REPLACE_APS.sub("", h_name)
				h_lat = place.geo_location['lat']
				h_lon = place.geo_location['lng']
				data = NearbyHospitals(hospitalname=h_name,Lat=h_lat,Lng=h_lon)
				data.save()
		except Exception as e:
			print("Google Places API error:", e)
			messages.info(request, "Could not fetch nearby hospitals. Please try again.")
			
		return redirect('/maps') 
	else:
		return render(request,'U_NearbyHospitals.html',{})

def maps(request):
	userId = request.session['UserId']
	user = userDetails.objects.all().filter(id = userId)
	StoreData = NearbyHospitals.objects.all()
	StoreDataStr = serializers.serialize("json",StoreData,cls=DjangoJSONEncoder)
	return render(request, 'maps.html', {'StoreDataStr':StoreDataStr,'user':user})


# =============================================
#  PROFILE
# =============================================

def Profile(request):
	if request.method == "POST":
		userId = request.session['UserId']
		Name= request.POST['name']
		Age= request.POST['age']
		Phone= request.POST['phone']
		Email= request.POST['email']
		Address= request.POST['address']
		userDetails.objects.filter(id=userId).update(Name=Name,Age=Age,Phone=Phone,Email=Email,Address=Address)
		messages.info(request,"Details Updated")
		return redirect('/Profile/')
	else:
		userId = request.session['UserId']
		details = userDetails.objects.filter(id=userId)
		return render(request,"Profile.html",{'details':details})


from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator

# =============================================
#  CHATBOT (Feature 3)
# =============================================

@method_decorator(csrf_exempt, name='dispatch')
class Message(View):
	def post(self, request):
		msg = request.POST.get('message', '')
		img = request.FILES.get('image')

		# ── Scenario 1: Image Analysis ───────────────────────────────────
		if img:
			try:
				from .cnn_model import predict_medical_image
				result = predict_medical_image(img)
				
				if result.get('success'):
					cls = result['predicted_class']
					conf = result['confidence']
					risk = result['risk_level']
					advices = result['advice']
					
					# Build a readable multi-line response
					response = (
						f"🔍 **Image Analysis Result:**\n\n"
						f"**Condition:** {cls}\n"
						f"**Confidence:** {conf}%\n"
						f"**Risk Level:** {risk}\n\n"
						f"💡 **Medical Advice:**\n" + 
						"\n".join([f"• {a}" for a in advices]) +
						"\n\n*Note: This is an AI-generated assessment. Please consult a professional.*"
					)
				else:
					response = f"⚠️ Image analysis failed: {result.get('error', 'Unknown error')}"
			except Exception as e:
				response = f"⚠️ Error processing image: {str(e)}"
		
		# ── Scenario 2: Regular Chat ─────────────────────────────────────
		else:
			if not msg or not msg.strip():
				return JsonResponse({'respond': 'Please type a message.', 'respond1': 'False'})

			msg_clean  = msg.strip()
			msg_lower  = msg_clean.lower()

			# Collapse repeated chars for matching: "hiii" → "hi", "heyyy" → "hey"
			msg_deduped = re.sub(r'(.)\1+', r'\1', msg_lower)

			# Greeting patterns
			GREETING_RE = re.compile(
				r'^(h[iye]+|hel+o*|greetings?|good\s*(morning|evening|afternoon|day)|'
				r'hi\s*there|hey\s*there|howdy|what\'?s\s*up|sup)[\s!.,]*$'
			)
			# Goodbye / thanks patterns
			GOODBYE_RE = re.compile(
				r'^(by+e*|good\s*by+e*|see\s*you|see\s*ya|take\s*care|'
				r'thank(s| you)*|ok+|okay+|alright|great|cool|noted)[\s!.,]*$'
			)
			# "My name is ..." pattern
			name_match = re.search(r"my name is (\w+)", msg_clean, re.IGNORECASE)

			if name_match:
				name = name_match.group(1)
				response = f"Hello {name}! How can I assist you today?"
			elif GREETING_RE.match(msg_deduped) or (len(msg_deduped) <= 3 and msg_deduped not in ('flu',)):
				response = (
					"Hello! 👋 I'm your AI Medical Assistant. How can I help you today? "
					"Please describe your symptoms or ask a health-related question."
				)
			elif GOODBYE_RE.match(msg_deduped):
				response = (
					"You're welcome! Take care and stay healthy. 😊 "
					"Feel free to come back if you have more questions."
				)
			else:
				response = chatbot_response(msg_clean)
		
		# ── Save Chat Log ────────────────────────────────────────────────
		user_id = request.session.get('UserId')
		log_msg = msg if msg else "[Medical Image Uploaded]"
		
		if user_id:
			try:
				user = userDetails.objects.get(id=user_id)
				ChatLog.objects.create(User=user, Message=log_msg, Response=response)
			except userDetails.DoesNotExist:
				ChatLog.objects.create(Message=log_msg, Response=response)
		else:
			ChatLog.objects.create(Message=log_msg, Response=response)
		
		return JsonResponse({'respond': response})


# =============================================
#  DASHBOARD (Feature 9)
# =============================================

def Dashboard(request):
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')
	
	user = userDetails.objects.get(id=userId)
	
	# Stats for dashboard
	appointment_count = Appointment.objects.filter(User=user).count()
	prediction_count = SymptomPrediction.objects.filter(User=user).count()
	history_count = MedicalHistory.objects.filter(User=user).count()
	
	# Recent predictions
	recent_predictions = SymptomPrediction.objects.filter(User=user)[:3]
	# Upcoming appointments
	from datetime import date
	upcoming_appointments = Appointment.objects.filter(User=user, Date__gte=date.today(), Status__in=['Pending','Confirmed'])[:3]
	
	context = {
		'user': user,
		'appointment_count': appointment_count,
		'prediction_count': prediction_count,
		'history_count': history_count,
		'recent_predictions': recent_predictions,
		'upcoming_appointments': upcoming_appointments,
	}
	return render(request, "Dashboard.html", context)


# =============================================
#  SYMPTOM CHECKER (Feature 2)
# =============================================

def Symptom_Checker(request):
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')
	
	if request.method == "POST":
		symptoms_text = request.POST.get('symptoms', '')
		
		if not symptoms_text.strip():
			messages.info(request, "Please enter your symptoms")
			return redirect('/Symptom_Checker/')
		
		# Check for emergency first
		emergency_check = check_emergency(symptoms_text)
		
		# Predict disease
		prediction = predict_disease_from_symptoms(symptoms_text)
		
		# Save prediction
		user = userDetails.objects.get(id=userId)
		SymptomPrediction.objects.create(
			User=user,
			Symptoms=symptoms_text,
			PredictedDisease=prediction['disease'],
			Confidence=prediction['confidence']
		)
		
		# Auto-add to medical history
		MedicalHistory.objects.create(
			User=user,
			Disease=prediction['disease'],
			Symptoms=symptoms_text,
			Treatment='Pending consultation'
		)
		
		# Load medicine data
		medicine_info = get_medicine_info(prediction['disease'])
		
		context = {
			'symptoms': symptoms_text,
			'prediction': prediction,
			'emergency': emergency_check,
			'medicine_info': medicine_info,
			'show_result': True,
		}
		return render(request, "Symptom_Checker.html", context)
	else:
		# Sync autocomplete with medical_dataset.json knowledge
		dataset_path = os.path.join(settings.BASE_DIR, 'medical_dataset.json')
		all_symptoms = []
		try:
			with open(dataset_path, 'r', encoding='utf-8') as f:
				medical_data = json.load(f)
				for item in medical_data:
					patterns = item.get('patterns', [])
					all_symptoms.extend(patterns)
		except Exception as e:
			print(f"Error loading medical dataset: {e}")
			pass
		
		all_symptoms = sorted(list(set(all_symptoms)))
		return render(request, "Symptom_Checker.html", {'all_symptoms': json.dumps(all_symptoms)})


def get_medicine_info(disease):
	"""Get medicine recommendation for a disease."""
	medicine_path = os.path.join(APP_BASE_DIR, 'medicine_data.json')
	try:
		with open(medicine_path, 'r', encoding='utf-8') as f:
			med_data = json.load(f)
		
		disease_map = med_data.get('disease_medicine_map', {})
		emergency_contacts = med_data.get('emergency_contacts', {})
		default_advice = med_data.get('default_advice', {})
		
		# Try exact match first, then partial match
		if disease in disease_map:
			info = disease_map[disease]
		else:
			# Partial match
			info = None
			for key in disease_map:
				if key.lower() in disease.lower() or disease.lower() in key.lower():
					info = disease_map[key]
					break
			if not info:
				info = default_advice
		
		info['emergency_contacts'] = emergency_contacts
		return info
	except:
		return {
			'medicines': ['Consult a doctor'],
			'precautions': ['Rest well', 'Stay hydrated'],
			'severity': 'Unknown',
			'emergency_contacts': {'Emergency': '112', 'Ambulance': '108'}
		}


# =============================================
#  DOCTOR APPOINTMENT BOOKING (Feature 4)
# =============================================

def ViewDoctors(request):
	doctors = DoctorInfo.objects.all()
	return render(request, "Appointments.html", {'doctors': doctors})

def BookAppointment(request):
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')
	
	if request.method == "POST":
		doctor_id = request.POST.get('doctor_id')
		date = request.POST.get('date')
		time = request.POST.get('time')
		reason = request.POST.get('reason', '')
		
		user = userDetails.objects.get(id=userId)
		doctor = DoctorInfo.objects.get(id=doctor_id)
		
		Appointment.objects.create(
			User=user,
			Doctor=doctor,
			Date=date,
			Time=time,
			Reason=reason
		)
		messages.info(request, f"Appointment booked with Dr. {doctor.Name} on {date}")
		return redirect('/My_Appointments/')
	else:
		doctors = DoctorInfo.objects.all()
		return render(request, "Book_Appointment.html", {'doctors': doctors})

def MyAppointments(request):
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')
	
	user = userDetails.objects.get(id=userId)
	appointments = Appointment.objects.filter(User=user)
	return render(request, "My_Appointments.html", {'appointments': appointments})

def ManageAppointments(request):
	"""Admin view for all appointments."""
	appointments = Appointment.objects.all()
	doctors = DoctorInfo.objects.all()
	return render(request, "Manage_Appointments.html", {'appointments': appointments, 'doctors': doctors})

def UpdateAppointmentStatus(request):
	if request.method == "POST":
		apt_id = request.POST.get('apt_id')
		status = request.POST.get('status')
		Appointment.objects.filter(id=apt_id).update(Status=status)
		messages.info(request, "Appointment status updated")
	return redirect('/Manage_Appointments/')

def AddDoctor(request):
	if request.method == "POST":
		name = request.POST.get('name')
		specialization = request.POST.get('specialization')
		hospital = request.POST.get('hospital')
		available_days = request.POST.get('available_days')
		available_time = request.POST.get('available_time')
		fee = request.POST.get('fee')
		phone = request.POST.get('phone')
		email = request.POST.get('email', '')
		
		DoctorInfo.objects.create(
			Name=name,
			Specialization=specialization,
			Hospital=hospital,
			AvailableDays=available_days,
			AvailableTime=available_time,
			Fee=fee,
			Phone=phone,
			Email=email
		)
		messages.info(request, f"Dr. {name} added successfully")
		return redirect('/Manage_Appointments/')
	else:
		return render(request, "Add_Doctor.html", {})

def DeleteDoctor(request, id):
	DoctorInfo.objects.filter(id=id).delete()
	messages.info(request, "Doctor removed")
	return redirect('/Manage_Appointments/')


# =============================================
#  MEDICAL HISTORY (Feature 5)
# =============================================

def ViewMedicalHistory(request):
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')
	
	user = userDetails.objects.get(id=userId)
	history = MedicalHistory.objects.filter(User=user)
	return render(request, "Medical_History.html", {'history': history, 'user': user})

def AddMedicalHistory(request):
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')
	
	if request.method == "POST":
		user = userDetails.objects.get(id=userId)
		disease = request.POST.get('disease')
		symptoms = request.POST.get('symptoms')
		doctor = request.POST.get('doctor_consulted', '')
		treatment = request.POST.get('treatment', '')
		prescription = request.POST.get('prescription', '')
		notes = request.POST.get('notes', '')
		
		MedicalHistory.objects.create(
			User=user,
			Disease=disease,
			Symptoms=symptoms,
			DoctorConsulted=doctor,
			Treatment=treatment,
			Prescription=prescription,
			Notes=notes
		)
		messages.info(request, "Medical record added")
		return redirect('/Medical_History/')
	else:
		return render(request, "Add_Medical_History.html", {})

def DeleteMedicalHistory(request, id):
	MedicalHistory.objects.filter(id=id).delete()
	messages.info(request, "Record deleted")
	return redirect('/Medical_History/')


# =============================================
#  EMERGENCY DETECTION (Feature 6)
# =============================================

def Emergency(request):
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')
	
	if request.method == "POST":
		symptoms_text = request.POST.get('symptoms', '')
		emergency_result = check_emergency(symptoms_text)
		prediction = predict_disease_from_symptoms(symptoms_text)
		
		context = {
			'symptoms': symptoms_text,
			'emergency': emergency_result,
			'prediction': prediction,
			'show_result': True,
		}
		return render(request, "Emergency.html", context)
	else:
		return render(request, "Emergency.html", {})


# =============================================
#  HEALTH REPORT (Feature 7)
# =============================================

def HealthReport(request):
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')
	
	user = userDetails.objects.get(id=userId)
	predictions = SymptomPrediction.objects.filter(User=user)
	history = MedicalHistory.objects.filter(User=user)
	appointments = Appointment.objects.filter(User=user)
	
	context = {
		'user': user,
		'predictions': predictions,
		'history': history,
		'appointments': appointments,
	}
	return render(request, "Health_Report.html", context)

def DownloadHealthReport(request):
	"""Generate PDF health report."""
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')
	
	user = userDetails.objects.get(id=userId)
	predictions = SymptomPrediction.objects.filter(User=user)
	history = MedicalHistory.objects.filter(User=user)
	appointments = Appointment.objects.filter(User=user)
	
	try:
		from xhtml2pdf import pisa
		from django.template.loader import render_to_string
		from io import BytesIO
		
		context = {
			'user': user,
			'predictions': predictions,
			'history': history,
			'appointments': appointments,
		}
		
		html_string = render_to_string('Health_Report_PDF.html', context)
		result = BytesIO()
		pdf = pisa.pisaDocument(BytesIO(html_string.encode("UTF-8")), result)
		
		if not pdf.err:
			response = HttpResponse(result.getvalue(), content_type='application/pdf')
			response['Content-Disposition'] = f'attachment; filename="Health_Report_{user.Name}.pdf"'
			return response
	except ImportError:
		messages.info(request, "PDF generation requires xhtml2pdf. Install it with: pip install xhtml2pdf")
	except Exception as e:
		messages.info(request, f"PDF generation error: {str(e)}")
	
	return redirect('/Health_Report/')


# =============================================
#  MEDICINE RECOMMENDATION (Feature 8)
# =============================================

def MedicineRecommendation(request):
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')
	
	if request.method == "POST":
		disease = request.POST.get('disease', '')
		medicine_info = get_medicine_info(disease)
		
		context = {
			'disease': disease,
			'medicine_info': medicine_info,
			'show_result': True,
		}
		return render(request, "Medicine_Recommendation.html", context)
	else:
		# Get list of diseases from predictions
		user = userDetails.objects.get(id=userId)
		predictions = SymptomPrediction.objects.filter(User=user).values_list('PredictedDisease', flat=True).distinct()
		return render(request, "Medicine_Recommendation.html", {'past_diseases': predictions})


# =============================================
#  CHATBOT MODEL TRAINING (Feature 12)
# =============================================

def train_chatbot_model(request):
	lemmatizer = WordNetLemmatizer()

	words = []
	classes = []
	documents = []
	ignore_words = ['?', '!']
	
	intents_path = os.path.join(APP_BASE_DIR, 'intents.json')
	data_file = open(intents_path).read()
	intents = json.loads(data_file)
	
	for intent in intents['intents']:
	    for pattern in intent['patterns']:
	        w = nltk.word_tokenize(pattern)
	        words.extend(w)
	        documents.append((w, intent['tag']))
	        if intent['tag'] not in classes:
	            classes.append(intent['tag'])

	words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_words]
	words = sorted(list(set(words)))
	classes = sorted(list(set(classes)))
	
	print(len(documents), "documents")
	print(len(classes), "classes", classes)
	print(len(words), "unique lemmatized words", words)

	pickle.dump(words, open(os.path.join(APP_BASE_DIR, 'words.pkl'), 'wb'))
	pickle.dump(classes, open(os.path.join(APP_BASE_DIR, 'classes.pkl'), 'wb'))
	
	training = []
	output_empty = [0] * len(classes)
	
	for doc in documents:
	    bag = []
	    pattern_words = doc[0]
	    pattern_words = [lemmatizer.lemmatize(word.lower()) for word in pattern_words]
	    for w in words:
	        bag.append(1) if w in pattern_words else bag.append(0)
	    output_row = list(output_empty)
	    output_row[classes.index(doc[1])] = 1
	    training.append([bag, output_row])
	
	random.shuffle(training)
	training = np.array(training, dtype=object)
	train_x = list(training[:,0])
	train_y = list(training[:,1])
	print("Training data created")
	
	model = Sequential()
	model.add(Dense(128, input_shape=(len(train_x[0]),), activation='relu'))
	model.add(Dropout(0.5))
	model.add(Dense(64, activation='relu'))
	model.add(Dropout(0.5))
	model.add(Dense(len(train_y[0]), activation='softmax'))
	model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
	hist = model.fit(np.array(train_x), np.array(train_y), epochs=200, batch_size=5, verbose=1)
	score = model.evaluate(np.array(train_x), np.array(train_y), verbose=0)
	Training_Accuracy = score[1]*100
	print('Training Accuracy=', Training_Accuracy)
	model.save(os.path.join(APP_BASE_DIR, 'chatbot_model.h5'))

	print("model created")
	return JsonResponse({"message": "Chatbot model trained successfully", "accuracy": Training_Accuracy})


# =============================================
#  ADMIN CHAT LOGS
# =============================================

def ViewChatLogs(request):
	logs = ChatLog.objects.all()[:100]
	return render(request, "Chat_Logs.html", {'logs': logs})


# =============================================
#  DEMO & UTILITY
# =============================================

def Demo(request):
	return render(request,"Demo.html",{})


def Logout(request):
	request.session.flush()
	return redirect("/")


# =============================================
#  IMAGE RECOGNITION & DISEASE DETECTION (CNN)
# =============================================

def ImageRecognition(request):
	"""General Medical Image Disease Detection using CNN."""
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')

	result = None
	if request.method == 'POST':
		image_file = request.FILES.get('image_file')
		if not image_file:
			messages.error(request, 'Please upload an image.')
			return redirect('/Image_Recognition/')

		# Validate file type
		allowed_types = ['image/jpeg', 'image/png', 'image/jpg', 'image/bmp', 'image/webp']
		if image_file.content_type not in allowed_types:
			messages.error(request, 'Invalid file format. Please upload JPEG, PNG, or BMP.')
			return redirect('/Image_Recognition/')

		try:
			from .cnn_model import predict_medical_image
			result = predict_medical_image(image_file)

			if result.get('success'):
				# Save to DB
				user = userDetails.objects.get(id=userId)
				# Reset file pointer before saving
				image_file.seek(0)
				pred = ImagePrediction.objects.create(
					User=user,
					ImageType='medical',
					PredictedClass=result['predicted_class'],
					Confidence=result['confidence'],
					RiskLevel=result.get('risk_level', 'Unknown'),
					ModelType=result.get('model_type', 'CNN'),
				)
				pred.Image = image_file
				pred.save()
		except Exception as e:
			result = {'success': False, 'error': str(e)}

	# History
	try:
		user = userDetails.objects.get(id=userId)
		history = ImagePrediction.objects.filter(User=user, ImageType='medical')[:10]
	except Exception:
		history = []

	return render(request, 'Image_Recognition.html', {
		'result': result,
		'history': history,
	})


def XRayRecognition(request):
	"""Chest X-Ray Disease Detection using CNN (Pneumonia / COVID-19 / Normal)."""
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')

	result = None
	if request.method == 'POST':
		image_file = request.FILES.get('xray_file')
		if not image_file:
			messages.error(request, 'Please upload an X-Ray image.')
			return redirect('/XRay_Recognition/')

		allowed_types = ['image/jpeg', 'image/png', 'image/jpg', 'image/bmp', 'image/webp']
		if image_file.content_type not in allowed_types:
			messages.error(request, 'Invalid file format. Please upload JPEG or PNG.')
			return redirect('/XRay_Recognition/')

		try:
			from .cnn_model import predict_xray
			result = predict_xray(image_file)

			if result.get('success'):
				user = userDetails.objects.get(id=userId)
				image_file.seek(0)
				pred = ImagePrediction.objects.create(
					User=user,
					ImageType='xray',
					PredictedClass=result['predicted_class'],
					Confidence=result['confidence'],
					RiskLevel=result.get('risk_level', 'Unknown'),
					ModelType=result.get('model_type', 'CNN'),
				)
				pred.Image = image_file
				pred.save()
		except Exception as e:
			result = {'success': False, 'error': str(e)}

	# History
	try:
		user = userDetails.objects.get(id=userId)
		history = ImagePrediction.objects.filter(User=user, ImageType='xray')[:10]
	except Exception:
		history = []

	return render(request, 'XRay_Recognition.html', {
		'result': result,
		'history': history,
	})


def BoneFractureXRay(request):
	"""Bone Fracture Detection from X-Ray images using CNN + radiological analysis."""
	userId = request.session.get('UserId')
	if not userId:
		return redirect('/User_Login/')

	result = None
	if request.method == 'POST':
		image_file = request.FILES.get('xray_file')
		if not image_file:
			messages.error(request, 'Please upload a bone X-Ray image.')
			return redirect('/Bone_Fracture_XRay/')

		allowed_types = ['image/jpeg', 'image/png', 'image/jpg', 'image/bmp', 'image/webp']
		if image_file.content_type not in allowed_types:
			messages.error(request, 'Invalid file format. Please upload JPEG or PNG.')
			return redirect('/Bone_Fracture_XRay/')

		try:
			from .cnn_model import predict_bone_fracture
			result = predict_bone_fracture(image_file)

			if result.get('success'):
				user = userDetails.objects.get(id=userId)
				image_file.seek(0)
				pred = ImagePrediction.objects.create(
					User=user,
					ImageType='fracture',
					PredictedClass=result['predicted_class'],
					Confidence=result['confidence'],
					RiskLevel=result.get('risk_level', 'Unknown'),
					ModelType=result.get('model_type', 'Fracture CNN'),
				)
				pred.Image = image_file
				pred.save()
		except Exception as e:
			result = {'success': False, 'error': str(e)}

	# History
	try:
		user = userDetails.objects.get(id=userId)
		history = ImagePrediction.objects.filter(User=user, ImageType='fracture')[:10]
	except Exception:
		history = []

	return render(request, 'BoneFracture_XRay.html', {
		'result': result,
		'history': history,
	})

