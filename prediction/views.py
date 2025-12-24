
import pickle
import numpy as np
import pandas as pd




import pandas as pd
from .models import Employee
from django.db import models
from django.http import HttpResponse
from .models import PredictionRecord
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout

from django.contrib.auth.models import User
from django.contrib import messages
from django.shortcuts import get_object_or_404
from django.urls import reverse
import os
from django.conf import settings
from .models import CompanyDataset
from django.contrib.auth.decorators import login_required


# ---------- LOAD ML MODEL (safe) ----------
MODEL_PATH = os.path.join(settings.BASE_DIR, 'prediction', 'attrition_model.pkl')
model = None
_model_load_error = None
try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
except Exception as e:
    # store the exception so UI can show helpful message
    _model_load_error = str(e)
    model = None

# Feature order expected by the model (keep synced with training)
FEATURE_NAMES = [
    'age', 'businesstravel', 'dailyrate', 'department', 'distancefromhome',
    'education', 'educationfield', 'employeecount', 'employeenumber',
    'environmentsatisfaction', 'gender', 'hourlyrate', 'jobinvolvement',
    'joblevel', 'jobrole', 'jobsatisfaction', 'maritalstatus', 'monthlyincome',
    'monthlyrate', 'numcompaniesworked', 'over18', 'overtime',
    'percentsalaryhike', 'performancerating', 'relationshipsatisfaction',
    'standardhours', 'stockoptionlevel', 'totalworkingyears',
    'trainingtimeslastyear', 'worklifebalance', 'yearsatcompany',
    'yearsincurrentrole', 'yearssincelastpromotion', 'yearswithcurrmanager',
    'overtime_flag', 'income_bucket', 'tenure_years', 'dept_avg_salary_ratio',
    'satisfaction_index'
]


# ---------- AUTH / USER HANDLERS ----------

def register(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        email = request.POST.get('email')
        password = request.POST.get('password')
        confirm = request.POST.get('confirm')

        if password != confirm:
            return render(request, 'register.html', {'error': 'Passwords do not match'})

        if User.objects.filter(username=username).exists():
            return render(request, 'register.html', {'error': 'Username already exists'})

        User.objects.create_user(username=username, email=email, password=password)
        return redirect('login')

    return render(request, 'register.html')


def user_login(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')

        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            next_url = request.GET.get('next') or request.POST.get('next')
            if next_url:
                return redirect(next_url)
            return redirect('home')
        else:
            return render(request, 'login.html', {'error': 'Invalid username or password'})

    return render(request, 'login.html')


def user_logout(request):
    logout(request)
    return redirect('login')


# ---------- HOME / DASHBOARD ----------

from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from .models import CompanyDataset
import pandas as pd
import os

@login_required
def home(request):
    latest_dataset = CompanyDataset.objects.order_by('-uploaded_at').first()

    # Default empty dashboard
    context = {
        'total_employees': 0,
        'total_left': 0,
        'attrition_rate': 0,
        'departments': [],
        'yes_counts': [],
        'no_counts': [],
        'high_risk_dept': 'N/A',
        'error_message': ''
    }

    # No dataset uploaded
    if not latest_dataset:
        context['error_message'] = 'No dataset uploaded yet.'
        return render(request, 'home.html', context)

    # File path safety check
    csv_path = latest_dataset.file.path
    if not os.path.exists(csv_path):
        context['error_message'] = 'Uploaded dataset file not found. Please upload again.'
        return render(request, 'home.html', context)

    # Read CSV
    df = pd.read_csv(csv_path)

    # Normalize column names
    df.columns = df.columns.str.lower().str.strip()

    # Required columns check
    required_cols = ['attrition', 'department']
    for col in required_cols:
        if col not in df.columns:
            context['error_message'] = f'Missing required column: {col}'
            return render(request, 'home.html', context)

    # Normalize attrition values
    df['attrition'] = df['attrition'].astype(str).str.lower().str.strip()

    # Dashboard calculations
    total_employees = len(df)
    total_left = (df['attrition'] == 'yes').sum()
    attrition_rate = round((total_left / total_employees) * 100, 2) if total_employees else 0

    # Department-wise summary
    summary = (
        df.groupby('department')['attrition']
        .value_counts()
        .unstack(fill_value=0)
    )

    departments = summary.index.tolist()
    yes_counts = summary.get('yes', pd.Series([0]*len(departments))).tolist()
    no_counts = summary.get('no', pd.Series([0]*len(departments))).tolist()

    high_risk_dept = (
        departments[yes_counts.index(max(yes_counts))]
        if yes_counts else 'N/A'
    )

    # Final context
    context.update({
        'total_employees': total_employees,
        'total_left': total_left,
        'attrition_rate': attrition_rate,
        'departments': departments,
        'yes_counts': yes_counts,
        'no_counts': no_counts,
        'high_risk_dept': high_risk_dept,
    })

    return render(request, 'home.html', context)






# ---------- PREDICTION PAGE (USES ML MODEL) ----------



@login_required
def predict_attrition(request):
    context = {}

    # show model-load error message to admin/users (if model failed to load)
    if _model_load_error:
        context['model_error'] = "Model load error: " + _model_load_error
    

    if request.method == 'POST':
        # 1) Read values from the form (with safe defaults)
        try:
            age = float(request.POST.get('age', 35) or 35)
            income = float(request.POST.get('income', 5000) or 5000)
            overtime = request.POST.get('overtime', 'No')
            job_satisfaction = float(request.POST.get('job_satisfaction', 3) or 3)
            work_life_balance = float(request.POST.get('work_life_balance', 3) or 3)
            env_satisfaction = float(request.POST.get('env_satisfaction', 3) or 3)
            years_at_company = float(request.POST.get('years_at_company', 3) or 3)
            years_in_role = float(request.POST.get('years_in_role', 2) or 2)
            gender = request.POST.get('gender', 'Male')
            department = request.POST.get('department', 'Sales')
            job_role = request.POST.get('job_role', 'Sales Executive')
        except Exception:
            return render(request, 'predict.html', {'error': 'Invalid input - please check form values.'})

        # 2) Engineered features
        overtime_flag = 1 if overtime == "Yes" else 0

        if income < 3000:
            income_bucket = 0
        elif income < 7000:
            income_bucket = 1
        else:
            income_bucket = 2

        tenure_years = years_at_company
        dept_avg_salary_ratio = 1.0
        satisfaction_index = (job_satisfaction + work_life_balance + env_satisfaction) / 3.0

        # 3) Default / neutral values for remaining features
        data = {
            'age': age,
            'businesstravel': 'Travel_Rarely',
            'dailyrate': 500,
            'department': department,
            'distancefromhome': 5,
            'education': 3,
            'educationfield': 'Life Sciences',
            'employeecount': 1,
            'employeenumber': 1,
            'environmentsatisfaction': env_satisfaction,
            'gender': gender,
            'hourlyrate': 50,
            'jobinvolvement': 3,
            'joblevel': 2,
            'jobrole': job_role,
            'jobsatisfaction': job_satisfaction,
            'maritalstatus': 'Single',
            'monthlyincome': income,
            'monthlyrate': 10000,
            'numcompaniesworked': 1,
            'over18': 'Y',
            'overtime': overtime,
            'percentsalaryhike': 11,
            'performancerating': 3,
            'relationshipsatisfaction': 3,
            'standardhours': 80,
            'stockoptionlevel': 1,
            'totalworkingyears': years_at_company + 2,
            'trainingtimeslastyear': 2,
            'worklifebalance': work_life_balance,
            'yearsatcompany': years_at_company,
            'yearsincurrentrole': years_in_role,
            'yearssincelastpromotion': max(0, years_at_company - years_in_role),
            'yearswithcurrmanager': years_in_role,
            'overtime_flag': overtime_flag,
            'income_bucket': income_bucket,
            'tenure_years': tenure_years,
            'dept_avg_salary_ratio': dept_avg_salary_ratio,
            'satisfaction_index': satisfaction_index,
        }

        # 4) Build DataFrame with correct column order
        try:
            row = [data[col] for col in FEATURE_NAMES]
        except KeyError as e:
            return render(request, 'predict.html', {'error': f'Missing feature: {e}'})

        df = pd.DataFrame([row], columns=FEATURE_NAMES)

        # 4.1) Convert all string columns to pandas 'category' dtype
        for col in df.select_dtypes(include='object').columns:
            df[col] = df[col].astype('category')

        # 5) Get base probability from the model (if available)
        base_proba = 0.0
        if model is not None:
            try:
                if hasattr(model, "predict_proba"):
                    base_proba = model.predict_proba(df)[0][1] * 100
                else:
                    pred_label = model.predict(df)[0]
                    base_proba = 100.0 if (pred_label == 1 or str(pred_label).lower() == "yes") else 0.0
            except Exception as e:
                # don't crash — show a helpful message
                context['model_error'] = "Model prediction error: " + str(e)
                base_proba = 0.0
        else:
            # model not loaded
            context['model_error'] = "Prediction model is not available on the server."

        # 6) Add simple HR rule-based risk adjustments
        rule_score = 0.0
        if income < 3000:
            rule_score += 25
        if overtime == "Yes":
            rule_score += 15
        if satisfaction_index <= 2:
            rule_score += 25
        if years_at_company < 2:
            rule_score += 10

        risk_score = min(100.0, base_proba + rule_score)
        context['probability'] = round(float(risk_score), 2)

        # 7) Decide risk level based on hybrid risk score
        if risk_score >= 60:
            context['prediction'] = "High Attrition Risk"
            context['reason'] = (
                "The model and HR rules both indicate a strong likelihood that this "
                "employee may leave."
            )
            context['recommendation'] = (
                "Urgently review salary, workload, and job satisfaction. Schedule a "
                "one-on-one discussion and explore retention options such as promotion, "
                "role change, bonuses, or flexible hours."
            )
        elif risk_score >= 40:
            context['prediction'] = "Moderate Attrition Risk"
            context['reason'] = (
                "Some risk factors are present (e.g., lower satisfaction, overtime, or low income)."
            )
            context['recommendation'] = (
                "Monitor this employee closely. Discuss career growth, training opportunities, "
                "and work-life balance, and address concerns early."
            )
        else:
            context['prediction'] = "Low Attrition Risk"
            context['reason'] = (
                "The model and HR rules do not indicate a strong risk of attrition."
            )
            context['recommendation'] = (
                "Maintain current engagement strategies and continue regular feedback."
            )

        # 8) Save prediction to history
        if request.user.is_authenticated:
            try:
                PredictionRecord.objects.create(
                user=request.user,
                age=age,
                gender=gender,
                department=department,
                job_role=job_role,
                years_at_company=years_at_company,
                income=income,
                overtime=overtime,
                risk_label=context['prediction'],
                probability=context['probability']
            )

            except Exception as e:
                # do not block UI on DB error; show message
                messages.error(request, "Could not save prediction history: " + str(e))

    # GET request → just show empty form (or post results)
    return render(request, 'predict.html', context)




@login_required
def prediction_history(request):
    records = PredictionRecord.objects.filter(
        user=request.user
    ).order_by('-created_at')

    return render(
        request,
        'history.html',
        {'records': records}
    )


# views.py




@login_required
def upload_dataset(request):
    from .models import CompanyDataset

    if request.method == 'POST':
        uploaded_file = request.FILES.get('dataset')

        if not uploaded_file:
            return render(request, 'upload_dataset.html', {
                'error': 'Please select a file'
            })

        CompanyDataset.objects.create(
            uploaded_by=request.user,
            file=uploaded_file
        )

        return redirect('home')  # go to dashboard after upload

    return render(request, 'upload_dataset.html')


from reportlab.platypus import SimpleDocTemplate, Table
from reportlab.lib.pagesizes import A4
from django.http import HttpResponse
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
import matplotlib.pyplot as plt




@login_required
def download_pdf(request):
    dataset = CompanyDataset.objects.last()

    if not dataset:
        return HttpResponse("No dataset uploaded", status=400)

    df = pd.read_csv(dataset.file.path)

    # Normalize column names (handles EmployeeNumber / employeenumber / EMPLOYEENUMBER)
    df.columns = df.columns.str.lower().str.strip()

    required_cols = {
        'employeenumber': 'Employee ID',
        'age': 'Age',
        'gender': 'Gender',
        'department': 'Department',
        'jobrole': 'Job Role',
        'attrition': 'Attrition'
    }

    # Check required columns
    for col in required_cols:
        if col not in df.columns:
            return HttpResponse(f"Missing column: {col}", status=400)

    # Filter only Attrition = Yes
    df = df[df['attrition'].str.lower() == 'yes']

    # Rename columns for PDF
    df = df[list(required_cols.keys())]
    df.rename(columns=required_cols, inplace=True)

    # ---------------- PDF RESPONSE ----------------
    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = 'attachment; filename="attrition_report.pdf"'

    doc = SimpleDocTemplate(response, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    # Title
    elements.append(Paragraph(
        "<b>Employee Attrition Report</b>",
        styles['Title']
    ))

    elements.append(Paragraph(
        "Employees who have left the organization",
        styles['Normal']
    ))

    elements.append(Paragraph("<br/>", styles['Normal']))

    # Convert DataFrame → Table
    table_data = [df.columns.tolist()] + df.values.tolist()

    table = Table(table_data, repeatRows=1)

    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),

        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('FONT', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),

        ('BACKGROUND', (0, 1), (-1, -1), colors.whitesmoke),
    ]))

    elements.append(table)
    doc.build(elements)

    return response

