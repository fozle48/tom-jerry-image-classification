import streamlit as st
from ultralytics import YOLO
from PIL import Image

# অ্যাপের বেসিক সেটিংস
st.set_page_config(page_title="টম বনাম জেরি ক্লাসিফায়ার", page_icon="🐱")
st.title("🐱 Tom and Jerry Image Classifier")
st.write("এখানে ছবি আপলোড করুন, মডেল বলে দেবে এটি টম নাকি জেরি!")

# কাস্টম মডেল লোড করা (best.pt ফাইলটি এই একই ফোল্ডারে থাকতে হবে)
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# ইউজার ইন্টারফেস: ফাইল আপলোডার
uploaded_file = st.file_uploader("একটি ছবি সিলেক্ট করুন...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    # স্ক্রিনে আপলোড করা ছবি দেখানো
    st.image(image, caption="আপলোড করা ছবি", use_container_width=True)
    st.write("🔄 মডেল পরীক্ষা করছে...")
    
    # মডেল দিয়ে প্রেডিকশন করানো
    results = model(image)
    
    for result in results:
        probs = result.probs
        top1_id = probs.top1
        top1_conf = float(probs.top1conf) # কনফিডেন্স স্কোর (0 থেকে 1)
        class_name = result.names[top1_id].upper()
        accuracy_percent = top1_conf * 100
        
        # আমাদের শর্ত: ৭৫% এর নিচে কনফিডেন্স হলে বলবে "নিশ্চিত নই"
        THRESHOLD = 0.75
        
        st.subheader("ফলাফল:")
        if top1_conf < THRESHOLD:
            st.warning(f"🤔 আমি নিশ্চিত নই এটি টম নাকি জেরি। (কনফিডেন্স মাত্র: {accuracy_percent:.2f}%)")
        else:
            if class_name == "TOM":
                st.success(f"🐱 এটি হলো **TOM**! (অ্যাকিউরেসি: {accuracy_percent:.2f}%)")
            else:
                st.info(f"🐭 এটি হলো **JERRY**! (অ্যাকিউরেসি: {accuracy_percent:.2f}%)")