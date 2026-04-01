from django.urls import path
from django.conf import settings
from django.conf.urls.static import static
from .import views

from Health_App.views import Message


urlpatterns = [
				
				path('',views.Home,name='Home'),
				path('signup/', views.Admin_Signup, name='Admin_Signup'),
				path('signup', views.Admin_Signup, name='Admin_Signup_no_slash'),
				path('Admin_Login/',views.Admin_Login,name='Admin_Login'),
				path('User_Login/',views.User_Login,name='User_Login'),
				path('User_Registeration/',views.User_Registeration,name='User_Registeration'),
				path('Change_Password/',views.Change_Password,name='Change_Password'),
				path('View_Users/',views.View_Users,name="View_Users"),
				path('Manage_Question/',views.Manage_Question,name="Manage_Question"),
				path('Add_Question/',views.Add_Question,name="Add_Question"),
				path('Update_Question/',views.Update_Question,name="Update_Question"),
				path('Delete_Question/<int:id>',views.Delete_Question,name="Delete_Question"),
				path('U_NearbyHospitals/',views.U_NearbyHospitals,name='U_NearbyHospitals'),
				path('maps/',views.maps,name='maps'),
				path('Profile/',views.Profile,name='Profile'),
				path('Message/', Message.as_view(),name='Message'),
				path('train_model/', views.train_chatbot_model, name='train_model'),
				path('Demo/', views.Demo, name='Demo'),
				path('Example/', views.Example, name='Example'),
				path('Logout/',views.Logout,name='Logout'),

				# ===== NEW ROUTES =====
				# Dashboard
				path('Dashboard/',views.Dashboard,name='Dashboard'),
				
				# Symptom Checker
				path('Symptom_Checker/',views.Symptom_Checker,name='Symptom_Checker'),
				
				# Appointments
				path('ViewDoctors/',views.ViewDoctors,name='ViewDoctors'),
				path('Book_Appointment/',views.BookAppointment,name='Book_Appointment'),
				path('My_Appointments/',views.MyAppointments,name='My_Appointments'),
				path('Manage_Appointments/',views.ManageAppointments,name='Manage_Appointments'),
				path('Update_Appointment_Status/',views.UpdateAppointmentStatus,name='Update_Appointment_Status'),
				path('Add_Doctor/',views.AddDoctor,name='Add_Doctor'),
				path('Delete_Doctor/<int:id>',views.DeleteDoctor,name='Delete_Doctor'),
				
				# Medical History
				path('Medical_History/',views.ViewMedicalHistory,name='Medical_History'),
				path('Add_Medical_History/',views.AddMedicalHistory,name='Add_Medical_History'),
				path('Delete_Medical_History/<int:id>',views.DeleteMedicalHistory,name='Delete_Medical_History'),
				
				# Emergency
				path('Emergency/',views.Emergency,name='Emergency'),
				
				# Health Report
				path('Health_Report/',views.HealthReport,name='Health_Report'),
				path('Download_Health_Report/',views.DownloadHealthReport,name='Download_Health_Report'),
				
				# Medicine Recommendation
				path('Medicine_Recommendation/',views.MedicineRecommendation,name='Medicine_Recommendation'),
				
				# Chat Logs (Admin)
				path('Chat_Logs/',views.ViewChatLogs,name='Chat_Logs'),

				# ===== IMAGE RECOGNITION (CNN) =====
				path('Image_Recognition/', views.ImageRecognition, name='Image_Recognition'),
				path('XRay_Recognition/', views.XRayRecognition, name='XRay_Recognition'),
				path('Bone_Fracture_XRay/', views.BoneFractureXRay, name='Bone_Fracture_XRay'),

]

urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)