from django.db import models
from django.contrib.auth.hashers import make_password, check_password

# Create your models here.


class AdminDetails(models.Model):
	username = models.CharField(max_length=100,default=None)
	password = models.CharField(max_length=100,default=None)
	class Meta:
		db_table = 'AdminDetails'

class userDetails(models.Model):
	Username 	= models.CharField(max_length=100,default=None,null=True)
	Password 	= models.CharField(max_length=256,default=None,null=True)
	Name 		= models.CharField(max_length=100,default=None,null=True)
	Age 		= models.CharField(max_length=200,default=None,null=True)
	Phone 		= models.CharField(max_length=100,default=None,null=True)
	Email 		= models.CharField(max_length=100,default=None,null=True)
	Address 		= models.CharField(max_length=100,default=None,null=True)
	Lat 		= models.CharField(max_length=100,default=None,null=True)
	Lng 		= models.CharField(max_length=100,default=None,null=True)
	class Meta:
		db_table = 'userDetails'


class Question_Answer(models.Model):
	Question 		= models.CharField(max_length=100,default=None,null=True)
	Answer 			= models.CharField(max_length=500,default=None,null=True)
	Keywords 		= models.CharField(max_length=100,default=None,null=True)
	Tag 		= models.CharField(max_length=100,default=None,null=True)
	class Meta:
		db_table = 'Question_Answer'

class NearbyHospitals(models.Model):
	hospitalname = models.CharField(max_length = 1000,default = None)
	Lat = models.CharField(max_length = 1000,default = None)
	Lng = models.CharField(max_length = 1000,default = None)
	
	class Meta:
		db_table = 'NearbyHospitals'


# ===== NEW MODELS =====

class DoctorInfo(models.Model):
	Name = models.CharField(max_length=200)
	Specialization = models.CharField(max_length=200)
	Hospital = models.CharField(max_length=300, default='General Hospital')
	AvailableDays = models.CharField(max_length=200, default='Mon-Fri')
	AvailableTime = models.CharField(max_length=100, default='09:00 AM - 05:00 PM')
	Fee = models.DecimalField(max_digits=10, decimal_places=2, default=500.00)
	Phone = models.CharField(max_length=20, default='N/A')
	Email = models.CharField(max_length=100, null=True, blank=True)

	class Meta:
		db_table = 'DoctorInfo'

	def __str__(self):
		return f"Dr. {self.Name} - {self.Specialization}"


class Appointment(models.Model):
	STATUS_CHOICES = [
		('Pending', 'Pending'),
		('Confirmed', 'Confirmed'),
		('Completed', 'Completed'),
		('Cancelled', 'Cancelled'),
	]
	User = models.ForeignKey(userDetails, on_delete=models.CASCADE, related_name='appointments')
	Doctor = models.ForeignKey(DoctorInfo, on_delete=models.CASCADE, related_name='appointments')
	Date = models.DateField()
	Time = models.TimeField()
	Status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='Pending')
	Reason = models.TextField(null=True, blank=True)
	CreatedAt = models.DateTimeField(auto_now_add=True)

	class Meta:
		db_table = 'Appointments'
		ordering = ['-Date', '-Time']

	def __str__(self):
		return f"Appointment: {self.User.Name} with Dr. {self.Doctor.Name} on {self.Date}"


class MedicalHistory(models.Model):
	User = models.ForeignKey(userDetails, on_delete=models.CASCADE, related_name='medical_history')
	Disease = models.CharField(max_length=300)
	Symptoms = models.TextField()
	DoctorConsulted = models.CharField(max_length=200, null=True, blank=True)
	Treatment = models.TextField(null=True, blank=True)
	Prescription = models.TextField(null=True, blank=True)
	Date = models.DateField(auto_now_add=True)
	Notes = models.TextField(null=True, blank=True)

	class Meta:
		db_table = 'MedicalHistory'
		ordering = ['-Date']

	def __str__(self):
		return f"{self.User.Name} - {self.Disease} ({self.Date})"


class SymptomPrediction(models.Model):
	User = models.ForeignKey(userDetails, on_delete=models.CASCADE, related_name='predictions')
	Symptoms = models.TextField()
	PredictedDisease = models.CharField(max_length=300)
	Confidence = models.FloatField(default=0.0)
	Timestamp = models.DateTimeField(auto_now_add=True)

	class Meta:
		db_table = 'SymptomPredictions'
		ordering = ['-Timestamp']

	def __str__(self):
		return f"{self.User.Name}: {self.PredictedDisease} ({self.Timestamp})"


class ChatLog(models.Model):
	User = models.ForeignKey(userDetails, on_delete=models.CASCADE, related_name='chat_logs', null=True, blank=True)
	Message = models.TextField()
	Response = models.TextField()
	Timestamp = models.DateTimeField(auto_now_add=True)

	class Meta:
		db_table = 'ChatLogs'
		ordering = ['-Timestamp']

	def __str__(self):
		return f"Chat at {self.Timestamp}: {self.Message[:50]}..."


class ImagePrediction(models.Model):
	IMAGE_TYPE_CHOICES = [
		('xray', 'X-Ray'),
		('medical', 'Medical Image'),
	]
	User = models.ForeignKey(userDetails, on_delete=models.CASCADE, related_name='image_predictions', null=True, blank=True)
	Image = models.ImageField(upload_to='image_predictions/', null=True, blank=True)
	ImageType = models.CharField(max_length=20, choices=IMAGE_TYPE_CHOICES, default='medical')
	PredictedClass = models.CharField(max_length=300, default='Unknown')
	Confidence = models.FloatField(default=0.0)
	RiskLevel = models.CharField(max_length=50, default='Unknown')
	ModelType = models.CharField(max_length=200, default='CNN')
	Timestamp = models.DateTimeField(auto_now_add=True)

	class Meta:
		db_table = 'ImagePredictions'
		ordering = ['-Timestamp']

	def __str__(self):
		return f"{self.ImageType.upper()} Prediction: {self.PredictedClass} ({self.Confidence:.1f}%)"
