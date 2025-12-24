from django.db import models
from django.contrib.auth.models import User


class PredictionRecord(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    age = models.IntegerField()
    gender = models.CharField(max_length=10)
    department = models.CharField(max_length=50)
    job_role = models.CharField(max_length=50)

    years_at_company = models.IntegerField()
    income = models.FloatField()
    overtime = models.CharField(max_length=5)

    risk_label = models.CharField(max_length=50)
    probability = models.FloatField()

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.username} - {self.risk_label}"

    


class CompanyDataset(models.Model):
    file = models.FileField(upload_to='company_datasets/')
    uploaded_by = models.ForeignKey(User, on_delete=models.CASCADE)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Dataset uploaded by {self.uploaded_by.username} on {self.uploaded_at}"





class Employee(models.Model):
    employee_id = models.CharField(max_length=20, unique=True)
    age = models.IntegerField()
    gender = models.CharField(max_length=10)
    department = models.CharField(max_length=50)
    job_role = models.CharField(max_length=50)
    monthly_income = models.IntegerField()
    years_at_company = models.IntegerField()
    overtime = models.CharField(max_length=5)
    attrition = models.CharField(max_length=5)  # Yes / No

    def __str__(self):
        return self.employee_id










