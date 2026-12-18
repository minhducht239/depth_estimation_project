# DANH MỤC TÀI LIỆU THAM KHẢO & CITATION CHUẨN — NHÓM 2 (HUST)

**Đề tài:** Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh
**File BibTeX dùng cho LaTeX / Word / Overleaf:** [references.bib](references.bib)
**Thư mục PDF đầy đủ:** `papers/` *(đã thêm `papers/*.pdf` vào `.gitignore` để không bị chặn bởi giới hạn 2 MB khi commit lên GitHub).*

---

## PHẦN 1: 5 BÀI BÁO MÔ HÌNH TRIỂN KHAI

### [1] Pix2Pix — Conditional GAN (CVPR 2017)
- **File PDF:** [01_Pix2Pix_Isola_CVPR2017.pdf](01_Pix2Pix_Isola_CVPR2017.pdf)
- **IEEE:** P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros, "Image-to-Image Translation with Conditional Adversarial Networks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2017, pp. 1125–1134.
- **APA:** Isola, P., Zhu, J.-Y., Zhou, T., & Efros, A. A. (2017). Image-to-image translation with conditional adversarial networks. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 1125–1134. https://arxiv.org/abs/1611.07004
- **Trích dẫn nội dung dùng trong báo cáo:** Kiến trúc Generator U-Net có *skip connections*, Discriminator **PatchGAN `70×70`**, hàm mất mát $\mathcal{L}_{\text{cGAN}} + \lambda L_1$ (Mục 2.2.2, 3.2) và chứng minh `L1` thuần gây nhòe biên (*blurry*, Mục 4.1).

### [2] Marigold — Multi-step Latent Diffusion (CVPR 2024)
- **File PDF:** [02_Marigold_Ke_CVPR2024.pdf](02_Marigold_Ke_CVPR2024.pdf)
- **IEEE:** B. Ke, A. Obukhov, S. Huang, N. Metzger, R. C. Daudt, and K. Schindler, "Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 9492–9502.
- **APA:** Ke, B., Obukhov, A., Huang, S., Metzger, N., Daudt, R. C., & Schindler, K. (2024). Repurposing diffusion-based image generators for monocular depth estimation. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 9492–9502. https://arxiv.org/abs/2312.02145
- **Trích dẫn nội dung dùng trong báo cáo:** Kế thừa Latent Diffusion của Stable Diffusion v2, chuẩn hóa độ sâu *affine-invariant* (không gian `depth`), khử nhiễu đa bước DDIM ($\epsilon$-prediction) và *test-time ensembling* (Mục 3.1–3.3, 4.2).

### [3] DepthFM — Flow Matching (AAAI 2025)
- **File PDF:** [03_DepthFM_Gui_AAAI2025.pdf](03_DepthFM_Gui_AAAI2025.pdf)
- **IEEE:** M. Gui, J. Schusterbauer, U. Prestel, P. Ma, D. Kotovenko, O. Grebenkova, S. A. Baumann, V. T. Hu, and B. Ommer, "DepthFM: Fast Monocular Depth Estimation with Flow Matching," in *Proc. AAAI Conf. Artif. Intell. (AAAI)*, 2025.
- **APA:** Gui, M., Schusterbauer, J., Prestel, U., Ma, P., Kotovenko, D., Grebenkova, O., Baumann, S. A., Hu, V. T., & Ommer, B. (2025). DepthFM: Fast monocular depth estimation with flow matching. *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)*. https://arxiv.org/abs/2403.13788
- **Trích dẫn nội dung dùng trong báo cáo:** Áp dụng Flow Matching trên nền Stable Diffusion v2.1 đi theo quỹ đạo thẳng ODE (*direct transport*) rút ngắn số bước lấy mẫu xuống `1–4` bước, đầu ra *affine-invariant `depth`* (Mục 3, Bảng 1–2).

### [4] Lotus — 1-step Latent Diffusion (ICLR 2025)
- **File PDF:** [04_Lotus_He_ICLR2025.pdf](04_Lotus_He_ICLR2025.pdf)
- **IEEE:** J. He, H. Li, W. Yin, Y. Liang, L. Li, K. Zhou, H. Zhang, B. Liu, and Y.-C. Chen, "Lotus: Diffusion-based Visual Foundation Model for High-quality Dense Prediction," in *Int. Conf. Learn. Represent. (ICLR)*, 2025.
- **APA:** He, J., Li, H., Yin, W., Liang, Y., Li, L., Zhou, K., Zhang, H., Liu, B., & Chen, Y.-C. (2025). Lotus: Diffusion-based visual foundation model for high-quality dense prediction. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/2409.18124
- **Trích dẫn nội dung dùng trong báo cáo:** Phân tích nhược điểm phương sai lớn của $\epsilon$-prediction đa bước, đề xuất **$x_0$-prediction trong 1 bước ($T = 1$)** + *detail preserver*, cùng 2 biến thể `Lotus-G` (tạo sinh) & `Lotus-D` (hồi quy xác định) (Mục 3.2–3.4).

### [5] Depth Anything V2 — Baseline Discriminative (NeurIPS 2024)
- **File PDF:** [05_DepthAnythingV2_Yang_NeurIPS2024.pdf](05_DepthAnythingV2_Yang_NeurIPS2024.pdf)
- **IEEE:** L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, and H. Zhao, "Depth Anything V2," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 37, 2024.
- **APA:** Yang, L., Kang, B., Huang, Z., Zhao, Z., Xu, X., Feng, J., & Zhao, H. (2024). Depth Anything V2. *Advances in Neural Information Processing Systems (NeurIPS)*, 37. https://arxiv.org/abs/2406.09414
- **Trích dẫn nội dung dùng trong báo cáo:** Chiến lược huấn luyện teacher từ ảnh tổng hợp chính xác + `62M` ảnh thật nhãn giả (*pseudo-labels*); đầu ra bản Base là *relative inverse depth (`disparity`)*; bản Metric tách riêng Indoor/Outdoor.

---

## PHẦN 2: 5 BÀI BÁO BỘ DỮ LIỆU & CHUẨN ĐÁNH GIÁ

### [6] NYU Depth v2 (ECCV 2012)
- **File PDF:** [06_NYUDepthV2_Silberman_ECCV2012.pdf](06_NYUDepthV2_Silberman_ECCV2012.pdf)
- **IEEE:** N. Silberman, D. Hoiem, P. Kohli, and R. Fergus, "Indoor Segmentation and Support Inference from RGBD Images," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, Springer, 2012, pp. 746–760. DOI: `10.1007/978-3-642-33715-4_54`.
- **APA:** Silberman, N., Hoiem, D., Kohli, P., & Fergus, R. (2012). Indoor segmentation and support inference from RGBD images. *European Conference on Computer Vision (ECCV)*, 746–760. https://doi.org/10.1007/978-3-642-33715-4_54
- **Vai trò:** Nguồn gốc bộ dữ liệu trong nhà `1,449` cặp ảnh RGB–Depth cảm biến Microsoft Kinect v1 (đã nội suy dày đặc `100%`).

### [7] KITTI Dataset (IJRR 2013)
- **File PDF:** [07_KITTI_Geiger_IJRR2013.pdf](07_KITTI_Geiger_IJRR2013.pdf)
- **IEEE:** A. Geiger, P. Lenz, C. Stiller, and R. Urtasun, "Vision meets Robotics: The KITTI Dataset," *Int. J. Robot. Res. (IJRR)*, vol. 32, no. 11, pp. 1231–1237, 2013. DOI: `10.1177/0278364913491297`.
- **APA:** Geiger, A., Lenz, P., Stiller, C., & Urtasun, R. (2013). Vision meets robotics: The KITTI dataset. *The International Journal of Robotics Research*, 32(11), 1231–1237. https://doi.org/10.1177/0278364913491297
- **Vai trò:** Nguồn gốc bộ dữ liệu ngoài trời thu thập bằng Velodyne HDL-64E LiDAR (`2–80 m`, khung hình siêu rộng `~375×1242`).

### [8] Eigen Split, Eigen Crop & Hệ thống chỉ số AbsRel / RMSE / $\delta_k$ (NeurIPS 2014)
- **File PDF:** [08_EigenDepth_Eigen_NeurIPS2014.pdf](08_EigenDepth_Eigen_NeurIPS2014.pdf)
- **IEEE:** D. Eigen, C. Puhrsch, and R. Fergus, "Depth Map Prediction from a Single Image using a Multi-Scale Deep Network," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 27, 2014, pp. 2366–2374.
- **APA:** Eigen, D., Puhrsch, C., & Fergus, R. (2014). Depth map prediction from a single image using a multi-scale deep network. *Advances in Neural Information Processing Systems (NeurIPS)*, 27, 2366–2374. https://arxiv.org/abs/1406.2283
- **Vai trò:** Chuẩn chia tập `795/654` (NYU) & `652` (KITTI Eigen Test), chuẩn cắt **Eigen Crop `[45:471, 41:601]`** và bộ chỉ số kinh điển `AbsRel`, `RMSE`, $\delta_1, \delta_2, \delta_3$ (`1.25^k`).

### [9] Garg Crop cho KITTI (ECCV 2016)
- **File PDF:** [09_GargCrop_Garg_ECCV2016.pdf](09_GargCrop_Garg_ECCV2016.pdf)
- **IEEE:** R. Garg, V. K. BG, G. Carneiro, and I. Reid, "Unsupervised CNN for Single View Depth Estimation: Geometry to the Rescue," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, Springer, 2016, pp. 740–756.
- **APA:** Garg, R., BG, V. K., Carneiro, G., & Reid, I. (2016). Unsupervised CNN for single view depth estimation: Geometry to the rescue. *European Conference on Computer Vision (ECCV)*, 740–756. https://arxiv.org/abs/1603.04992
- **Vai trò:** Chuẩn cắt tỷ lệ **Garg Crop `[0.4081H:0.9919H, 0.0359W:0.9641W]`** loại ~40% vùng bầu trời không có LiDAR trên KITTI.

### [10] MiDaS — Scale/Shift & Disparity Alignment (IEEE TPAMI 2022)
- **File PDF:** [10_MiDaS_Ranftl_TPAMI2022.pdf](10_MiDaS_Ranftl_TPAMI2022.pdf)
- **IEEE:** R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, and V. Koltun, "Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer," *IEEE Trans. Pattern Anal. Mach. Intell. (TPAMI)*, vol. 44, no. 3, pp. 1623–1637, 2022. DOI: `10.1109/TPAMI.2020.3019967`.
- **APA:** Ranftl, R., Lasinger, K., Hafner, D., Schindler, K., & Koltun, V. (2022). Towards robust monocular depth estimation: Mixing datasets for zero-shot cross-dataset transfer. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 44(3), 1623–1637. https://doi.org/10.1109/TPAMI.2020.3019967
- **Vai trò:** Chuẩn hóa giao thức đánh giá *zero-shot affine-invariant* bằng căn chỉnh bình phương tối thiểu **Scale/Shift ($s \cdot \hat{y} + t$)** trong không gian `disparity` ($1/d$) và `depth`.
