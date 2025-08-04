import gradio as gr
from Model.train_model import train_model
from Model.predict import predict_heart_failure


model, scaler = train_model("data/heart_failure_clinical_records_dataset.csv")


iface = gr.Interface(
    fn=lambda time, ejection_fraction, serum_creatinine, serum_sodium, age:
        predict_heart_failure(model, scaler, time, ejection_fraction, serum_creatinine, serum_sodium, age),
    inputs=[
        gr.Number(label="المدة بالايام - Time : "),
        gr.Number(label="نسبة قذف القلب - Ejection Fraction % : "),
        gr.Number(label="مستوى الكرياتينين في الدم - Serum Creatinine (مجم/ديسيلتر) : "),
        gr.Number(label="مستوى الصوديوم في الدم - Serum Sodium (مجم/ديسيلتر) : "),
        gr.Number(label="العمر - Age : ")
    ],
    outputs="text",
    title="نموذج التنبؤ بفشل القلب - Heart Failure Prediction",
    description="أدخل بيانات المريض للحصول على نتيجة التنبؤ إذا كان يعاني من فشل قلبي أو لا - Enter the data to get if you have heart failure or not"
)

iface.launch()
