import os
import tempfile
import streamlit as st
import numpy as np
import cv2
import nibabel as nib
import pydicom
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

st.set_page_config(
    page_title="Mo phong K-Space & Tai tao Anh MRI",
    layout="wide"
)

st.title("Công Cụ Mô Phỏng Không Gian K (K-Space) & Tái Tạo Ảnh MRI Sọ Não")
st.markdown(
    "Khảo sát trực quan tác động của việc cắt giảm dữ liệu Không gian K đến "
    "**Độ tương phản**, **Độ phân giải không gian** và **Nhiễu giả (Artifacts)**."
)

# ==============================================================================
# HÀM ĐỌC DỮ LIỆU ĐA ĐỊNH DẠNG (PNG/JPG, DICOM, NIfTI)
# ==============================================================================
def load_mri_data(file_obj=None, default_path="MRI_Brain_Axial_Chuan.png", slice_idx=150):
    if file_obj is not None:
        ext = os.path.splitext(file_obj.name)[1].lower()
        if ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tif']:
            file_bytes = np.asarray(bytearray(file_obj.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            return img.astype(np.float64)
        elif ext == '.dcm':
            ds = pydicom.dcmread(file_obj)
            img = ds.pixel_array.astype(np.float64)
            return (img - img.min()) / (img.max() - img.min() + 1e-8) * 255.0
        elif ext in ['.nii', '.gz']:
            suffix = '.nii.gz' if file_obj.name.endswith('.nii.gz') else '.nii'
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file_obj.read())
                tmp_path = tmp.name
            data = nib.load(tmp_path).get_fdata()
            os.remove(tmp_path)
            if data.ndim == 4:
                data = data[:, :, :, 0]
            safe_idx = min(max(0, slice_idx), data.shape[1] - 1)
            slice_2d = np.rot90(data[:, safe_idx, :], k=1)
            return (slice_2d - slice_2d.min()) / (slice_2d.max() - slice_2d.min() + 1e-8) * 255.0
    elif os.path.exists(default_path):
        img = cv2.imread(default_path, cv2.IMREAD_GRAYSCALE)
        return img.astype(np.float64)
    return None

# ==============================================================================
# THANH ĐIỀU KHIỂN BÊN TRÁI (SIDEBAR)
# ==============================================================================
st.sidebar.header("1. Dữ liệu ảnh MRI đầu vào")
uploaded_file = st.sidebar.file_uploader(
    "Tải ảnh MRI sọ não (.png, .jpg, .dcm, .nii, .nii.gz)",
    type=["png", "jpg", "jpeg", "dcm", "nii", "gz"]
)

slice_selector = 150
if uploaded_file is not None and uploaded_file.name.lower().endswith(('.nii', '.gz')):
    slice_selector = st.sidebar.slider("Chọn vị trí lát cắt Axial (Y)", 20, 180, 150)

st.sidebar.header("2. Thiết lập Mặt nạ K-Space")
mask_type = st.sidebar.selectbox(
    "Chọn loại mặt nạ suy giảm:",
    [
        "Low-pass Circular (Giữ vùng tâm - Tần số thấp)",
        "High-pass Circular (Đục lỗ tâm - Chỉ giữ vùng biên)",
        "Cartesian Ngang (Cắt giảm dòng mã hóa pha ky)",
        "Cartesian Dọc (Cắt giảm cột mã hóa tần số kx)"
    ]
)

if "Circular" in mask_type:
    radius_pct = st.sidebar.slider(
        "Tỷ lệ bán kính cắt K-space R (% so với nửa chiều rộng ảnh):",
        min_value=5, max_value=100, value=27, step=1
    )
else:
    keep_pct = st.sidebar.slider(
        "Tỷ lệ dòng/cột K-space giữ lại (%):",
        min_value=10, max_value=100, value=25, step=5
    )

# ==============================================================================
# XỬ LÝ TÍN HIỆU & TÁI TẠO ẢNH
# ==============================================================================
I_xy = load_mri_data(uploaded_file, slice_idx=slice_selector)

if I_xy is not None:
    # Chuẩn hóa về ma trận vuông để mặt nạ hình tròn đồng nhất theo 2 trục
    h, w = I_xy.shape
    size = max(h, w)
    square_img = np.zeros((size, size), dtype=np.float64)
    square_img[(size - h)//2 : (size - h)//2 + h, (size - w)//2 : (size - w)//2 + w] = I_xy
    I_xy = square_img

    # Biến đổi 2D-FFT sang Không gian K số phức
    K_uv = np.fft.fftshift(np.fft.fft2(I_xy))
    center = size // 2
    u, v = np.ogrid[:size, :size]
    dist = np.sqrt((u - center)**2 + (v - center)**2)

    # Tạo mặt nạ nhị phân M(u,v)
    if "Low-pass" in mask_type:
        R_px = int((radius_pct / 100.0) * center)
        mask = (dist <= R_px).astype(np.float64)
        param_desc = f"Bán kính tâm R = {R_px} px ({radius_pct}%)"
    elif "High-pass" in mask_type:
        r_px = int((radius_pct / 100.0) * center)
        mask = (dist > r_px).astype(np.float64)
        param_desc = f"Bán kính đục lỗ r = {r_px} px ({radius_pct}%)"
    elif "Cartesian Ngang" in mask_type:
        mask = np.zeros((size, size), dtype=np.float64)
        step = max(1, int(round(100.0 / keep_pct)))
        mask[::step, :] = 1.0
        param_desc = f"Giữ lại {np.mean(mask)*100:.1f}% dòng ngang (bước nhảy {step})"
    else:
        mask = np.zeros((size, size), dtype=np.float64)
        step = max(1, int(round(100.0 / keep_pct)))
        mask[:, ::step] = 1.0
        param_desc = f"Giữ lại {np.mean(mask)*100:.1f}% cột dọc (bước nhảy {step})"

    # Nhân mặt nạ và tái tạo bằng 2D-IFFT
    K_masked = K_uv * mask
    S_masked = np.log1p(np.abs(K_masked))
    I_recon = np.abs(np.fft.ifft2(np.fft.ifftshift(K_masked)))

    # Tính chỉ số PSNR và SSIM
    data_range = I_xy.max() - I_xy.min()
    val_psnr = psnr(I_xy, I_recon, data_range=data_range) if np.std(I_xy - I_recon) > 1e-10 else 100.0
    val_ssim = ssim(I_xy, I_recon, data_range=data_range)
    actual_data_pct = np.mean(mask) * 100

    # ==========================================================================
    # HIỂN THỊ 3 KHUNG HÌNH TRỰC QUAN
    # ==========================================================================
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("1. Ảnh MRI gốc I(x, y)")
        fig1, ax1 = plt.subplots(figsize=(5, 5))
        ax1.imshow(I_xy, cmap='gray', vmin=0, vmax=255)
        ax1.axis('off')
        st.pyplot(fig1)
        plt.close(fig1)
        st.caption(f"Kích thước: {size} x {size} px | 100% dữ liệu")

    with col2:
        st.subheader("2. Bản đồ K-Space bị che")
        fig2, ax2 = plt.subplots(figsize=(5, 5))
        ax2.imshow(S_masked, cmap='gray')
        ax2.axis('off')
        st.pyplot(fig2)
        plt.close(fig2)
        st.caption(f"{param_desc} | Giữ lại: {actual_data_pct:.2f}%")

    with col3:
        st.subheader("3. Ảnh MRI tái tạo (2D-IFFT)")
        fig3, ax3 = plt.subplots(figsize=(5, 5))
        ax3.imshow(I_recon, cmap='gray', vmin=0, vmax=255)
        ax3.axis('off')
        st.pyplot(fig3)
        plt.close(fig3)
        st.caption(f"PSNR = {val_psnr:.2f} dB | SSIM = {val_ssim:.4f}")

    # ==========================================================================
    # CHỈ SỐ ĐỊNH LƯỢNG & NHẬN XÉT VẬT LÝ TỰ ĐỘNG
    # ==========================================================================
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Tỷ lệ dữ liệu K-Space thu nhận", f"{actual_data_pct:.2f}%")
    m2.metric("Chỉ số PSNR (Tín hiệu/Nhiễu)", f"{val_psnr:.2f} dB")
    m3.metric("Chỉ số SSIM (Tương đồng cấu trúc)", f"{val_ssim:.4f}")

    st.subheader("Phân tích & Nhận xét vật lý tự động")
    if "Low-pass" in mask_type:
        if radius_pct < 20:
            st.warning(
                f"Mất độ phân giải không gian nghiêm trọng (Blurring): Bán kính tâm nhỏ ({radius_pct}%) chỉ giữ lại các tần số rất thấp. "
                "Độ tương phản mô mềm vẫn nhận diện được nhưng ranh giới rãnh vỏ não bị mờ nhòe nặng."
            )
        elif radius_pct < 60:
            st.info(
                f"Cân bằng tương phản - độ nét ở mức trung bình: Vùng tâm K-space bảo toàn tốt độ tương phản tổng thể (SSIM = {val_ssim:.4f}), "
                "nhưng thiếu tần số cao ở vùng biên gây làm trơn ranh giới và gợn sóng nhẹ (Gibbs ringing)."
            )
        else:
            st.success(
                f"Chất lượng tái tạo gần như nguyên bản (PSNR = {val_psnr:.2f} dB): Bán kính lớn bao phủ hầu hết năng lượng tín hiệu lẫn chi tiết biên tần số cao."
            )
    elif "High-pass" in mask_type:
        st.error(
            f"Triệt tiêu độ tương phản mô mềm (SSIM = {val_ssim:.4f}): Loại bỏ vùng tâm K-space đã xóa sổ năng lượng tần số thấp quyết định độ sáng nền và tương phản mô. "
            "Ảnh đầu ra chỉ còn lại các đường biên cạnh mảnh nét (tần số không gian cao)."
        )
    else:
        direction = "chiều dọc (trên - dưới)" if "Ngang" in mask_type else "chiều ngang (trái - phải)"
        if keep_pct < 50:
            st.error(
                f"Nhiễu giả xếp chồng nghiêm trọng (Aliasing / Wrap-around Artifacts): Chỉ giữ lại {actual_data_pct:.1f}% dữ liệu vi phạm định lý lấy mẫu Nyquist. "
                f"Các cấu trúc hộp sọ bị nhân bản và chồng chéo nhiều lớp theo {direction}, che khuất nhu mô não."
            )
        elif keep_pct < 100:
            st.warning(
                f"Xuất hiện nhiễu gấp góc (Aliasing) mức trung bình (PSNR = {val_psnr:.2f} dB): Thu nhận cách quãng {actual_data_pct:.1f}% dữ liệu rút ngắn thời gian quét "
                f"nhưng tạo bóng ma xếp chồng theo {direction}."
            )
        else:
            st.success("Thu nhận đầy đủ 100% K-Space: Không phát sinh nhiễu xếp chồng, ảnh khôi phục hoàn hảo.")
else:
    st.info("Hãy tải lên tệp ảnh MRI sọ não ở thanh bên trái để bắt đầu mô phỏng!")
    