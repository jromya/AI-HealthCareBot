from django.test import TestCase, Client
from django.urls import reverse
from Health_App.models import (
    userDetails, AdminDetails, DoctorInfo, 
    Appointment, MedicalHistory, SymptomPrediction, ChatLog
)
from datetime import date, time


# =============================================
#  AUTHENTICATION TESTS
# =============================================
class AuthenticationTestCase(TestCase):
    """Tests for user registration, login, and password change."""

    def setUp(self):
        self.client = Client()
        self.user = userDetails.objects.create(
            Username='testuser',
            Password='test123',
            Name='Test User',
            Age='25',
            Phone='1234567890',
            Email='test@test.com',
            Address='Test Address'
        )
        self.admin = AdminDetails.objects.create(
            username='admin',
            password='admin123'
        )

    def test_user_registration(self):
        """Test user registration creates new user."""
        response = self.client.post('/User_Registeration/', {
            'name': 'New User',
            'age': '30',
            'phone': '9876543210',
            'email': 'new@test.com',
            'address': 'New Address',
            'Username': 'newuser',
            'Password': 'newpass123'
        })
        self.assertEqual(response.status_code, 302)
        self.assertTrue(userDetails.objects.filter(Username='newuser').exists())

    def test_duplicate_username_registration(self):
        """Test registration fails with duplicate username."""
        response = self.client.post('/User_Registeration/', {
            'name': 'Dup User',
            'age': '25',
            'phone': '1111111111',
            'email': 'dup@test.com',
            'address': 'Dup Address',
            'Username': 'testuser',  # Already exists
            'Password': 'pass123'
        })
        self.assertEqual(response.status_code, 302)
        self.assertEqual(userDetails.objects.filter(Username='testuser').count(), 1)

    def test_user_login_success(self):
        """Test successful user login."""
        response = self.client.post('/User_Login/', {
            'aname': 'testuser',
            'apass': 'test123'
        })
        self.assertEqual(response.status_code, 302)

    def test_user_login_failure(self):
        """Test login fails with wrong credentials."""
        response = self.client.post('/User_Login/', {
            'aname': 'testuser',
            'apass': 'wrongpass'
        })
        self.assertEqual(response.status_code, 302)

    def test_admin_login_success(self):
        """Test admin login."""
        response = self.client.post('/Admin_Login/', {
            'aname': 'admin',
            'apass': 'admin123'
        })
        self.assertEqual(response.status_code, 302)

    def test_admin_login_failure(self):
        """Test admin login with wrong credentials."""
        response = self.client.post('/Admin_Login/', {
            'aname': 'admin',
            'apass': 'wrongpass'
        })
        self.assertEqual(response.status_code, 200)

    def test_password_change(self):
        """Test password change functionality."""
        # Login first
        session = self.client.session
        session['UserId'] = self.user.id
        session['type_id'] = 'User'
        session['login'] = 'Yes'
        session.save()
        
        response = self.client.post('/Change_Password/', {
            'newpass': 'newpassword',
            'cpass': 'newpassword'
        })
        self.assertEqual(response.status_code, 302)

    def test_logout(self):
        """Test logout clears session."""
        response = self.client.get('/Logout/')
        self.assertEqual(response.status_code, 302)


# =============================================
#  PREDICTION / SYMPTOM CHECKER TESTS
# =============================================
class PredictionTestCase(TestCase):
    """Tests for symptom-based disease prediction."""

    def setUp(self):
        self.client = Client()
        self.user = userDetails.objects.create(
            Username='preduser',
            Password='pred123',
            Name='Pred User',
            Age='28',
            Phone='5555555555',
            Email='pred@test.com',
            Address='Pred Address'
        )

    def test_symptom_checker_page_loads(self):
        """Test symptom checker page loads for logged user."""
        session = self.client.session
        session['UserId'] = self.user.id
        session['type_id'] = 'User'
        session['login'] = 'Yes'
        session.save()
        
        response = self.client.get('/Symptom_Checker/')
        self.assertEqual(response.status_code, 200)

    def test_symptom_checker_redirect_no_login(self):
        """Test symptom checker redirects if not logged in."""
        response = self.client.get('/Symptom_Checker/')
        self.assertEqual(response.status_code, 302)

    def test_prediction_stored(self):
        """Test that predictions are stored in database."""
        session = self.client.session
        session['UserId'] = self.user.id
        session['type_id'] = 'User'
        session['login'] = 'Yes'
        session.save()
        
        response = self.client.post('/Symptom_Checker/', {'symptoms': 'headache fever cough'})
        self.assertEqual(response.status_code, 200)
        # Check prediction was saved
        self.assertTrue(SymptomPrediction.objects.filter(User=self.user).exists())

    def test_emergency_detection(self):
        """Test emergency detection with critical symptoms."""
        from Health_App.gui import check_emergency
        
        result = check_emergency("I have chest pain and breathing difficulty")
        self.assertTrue(result['is_emergency'])
        self.assertIn('chest pain', result['detected_keywords'])
        self.assertIn('breathing difficulty', result['detected_keywords'])

    def test_non_emergency_detection(self):
        """Test no emergency for non-critical symptoms."""
        from Health_App.gui import check_emergency
        
        result = check_emergency("I have a headache")
        self.assertFalse(result['is_emergency'])


# =============================================
#  CHATBOT TESTS
# =============================================
class ChatbotTestCase(TestCase):
    """Tests for chatbot messaging system."""

    def setUp(self):
        self.client = Client()
        self.user = userDetails.objects.create(
            Username='chatuser',
            Password='chat123',
            Name='Chat User',
            Age='22',
            Phone='6666666666',
            Email='chat@test.com',
            Address='Chat Address'
        )

    def test_chatbot_message_endpoint(self):
        """Test chatbot responds to messages."""
        session = self.client.session
        session['UserId'] = self.user.id
        session['type_id'] = 'User'
        session['login'] = 'Yes'
        session.save()
        
        response = self.client.post('/Message/', {'message': 'Hello'})
        self.assertEqual(response.status_code, 200)
        self.assertIn('respond', response.json())

    def test_chatbot_saves_log(self):
        """Test chat messages are saved to database."""
        session = self.client.session
        session['UserId'] = self.user.id
        session['type_id'] = 'User'
        session['login'] = 'Yes'
        session.save()
        
        self.client.post('/Message/', {'message': 'Hello'})
        self.assertTrue(ChatLog.objects.filter(User=self.user).exists())

    def test_demo_page_loads(self):
        """Test demo/chatbot page loads."""
        response = self.client.get('/Demo/')
        self.assertEqual(response.status_code, 200)


# =============================================
#  APPOINTMENT TESTS
# =============================================
class AppointmentTestCase(TestCase):
    """Tests for doctor appointment booking system."""

    def setUp(self):
        self.client = Client()
        self.user = userDetails.objects.create(
            Username='aptuser',
            Password='apt123',
            Name='Apt User',
            Age='35',
            Phone='7777777777',
            Email='apt@test.com',
            Address='Apt Address'
        )
        self.doctor = DoctorInfo.objects.create(
            Name='Test Doctor',
            Specialization='General',
            Hospital='Test Hospital',
            AvailableDays='Mon-Fri',
            AvailableTime='09:00-17:00',
            Fee=500,
            Phone='8888888888'
        )

    def test_book_appointment(self):
        """Test appointment booking."""
        session = self.client.session
        session['UserId'] = self.user.id
        session['type_id'] = 'User'
        session['login'] = 'Yes'
        session.save()
        
        response = self.client.post('/Book_Appointment/', {
            'doctor_id': self.doctor.id,
            'date': '2026-04-01',
            'time': '10:00',
            'reason': 'Routine checkup'
        })
        self.assertEqual(response.status_code, 302)
        self.assertTrue(Appointment.objects.filter(User=self.user, Doctor=self.doctor).exists())

    def test_view_appointments(self):
        """Test viewing appointments."""
        Appointment.objects.create(
            User=self.user,
            Doctor=self.doctor,
            Date=date(2026, 4, 1),
            Time=time(10, 0),
            Reason='Test'
        )
        
        session = self.client.session
        session['UserId'] = self.user.id
        session['type_id'] = 'User'
        session['login'] = 'Yes'
        session.save()
        
        response = self.client.get('/My_Appointments/')
        self.assertEqual(response.status_code, 200)

    def test_doctor_info_model(self):
        """Test DoctorInfo model."""
        self.assertEqual(str(self.doctor), "Dr. Test Doctor - General")
        self.assertEqual(self.doctor.Fee, 500)


# =============================================
#  MEDICAL HISTORY TESTS
# =============================================
class MedicalHistoryTestCase(TestCase):
    """Tests for medical history management."""

    def setUp(self):
        self.client = Client()
        self.user = userDetails.objects.create(
            Username='histuser',
            Password='hist123',
            Name='Hist User',
            Age='40',
            Phone='9999999999',
            Email='hist@test.com',
            Address='Hist Address'
        )

    def test_add_medical_history(self):
        """Test adding medical history."""
        session = self.client.session
        session['UserId'] = self.user.id
        session['type_id'] = 'User'
        session['login'] = 'Yes'
        session.save()
        
        response = self.client.post('/Add_Medical_History/', {
            'disease': 'Common Cold',
            'symptoms': 'Cough, Fever',
            'doctor_consulted': 'Dr. Smith',
            'treatment': 'Rest and fluids',
            'prescription': 'Paracetamol',
            'notes': 'Follow up in 3 days'
        })
        self.assertEqual(response.status_code, 302)
        self.assertTrue(MedicalHistory.objects.filter(User=self.user, Disease='Common Cold').exists())

    def test_view_medical_history(self):
        """Test viewing medical history."""
        MedicalHistory.objects.create(
            User=self.user,
            Disease='Flu',
            Symptoms='Fever, Body ache'
        )
        
        session = self.client.session
        session['UserId'] = self.user.id
        session['type_id'] = 'User'
        session['login'] = 'Yes'
        session.save()
        
        response = self.client.get('/Medical_History/')
        self.assertEqual(response.status_code, 200)

    def test_delete_medical_history(self):
        """Test deleting medical history."""
        record = MedicalHistory.objects.create(
            User=self.user,
            Disease='Old Record',
            Symptoms='Test'
        )
        
        response = self.client.get(f'/Delete_Medical_History/{record.id}')
        self.assertEqual(response.status_code, 302)
        self.assertFalse(MedicalHistory.objects.filter(id=record.id).exists())
