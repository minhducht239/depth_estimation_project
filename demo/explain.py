"""Vietnamese explanations + inline SVG illustrations shown BEFORE each 3D result."""

PINHOLE_SVG = """
<svg viewBox="0 0 760 300" width="100%" style="max-width:760px;color:var(--body-text-color)"
     xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="13">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
            orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker>
  </defs>
  <!-- optical axis -->
  <line x1="60" y1="170" x2="720" y2="170" stroke="currentColor" stroke-dasharray="4 4" opacity=".45"/>
  <text x="600" y="190" fill="currentColor" opacity=".7">trục quang học (Z)</text>
  <!-- camera centre -->
  <circle cx="70" cy="170" r="7" fill="#e5484d"/>
  <text x="40" y="200" fill="currentColor">Tâm camera O</text>
  <!-- image plane -->
  <rect x="200" y="70" width="10" height="200" fill="#3e63dd" opacity=".25" stroke="#3e63dd"/>
  <text x="168" y="60" fill="#3e63dd">mặt phẳng ảnh</text>
  <line x1="70" y1="285" x2="205" y2="285" stroke="currentColor" marker-start="url(#arr)" marker-end="url(#arr)"/>
  <text x="125" y="280" fill="currentColor">f</text>
  <!-- pixel -->
  <circle cx="205" cy="125" r="5" fill="#ffb224"/>
  <text x="215" y="118" fill="#ffb224">pixel p = (u, v)</text>
  <!-- ray -->
  <line x1="70" y1="170" x2="600" y2="-3" stroke="#ffb224" stroke-width="2" stroke-dasharray="7 4"/>
  <!-- 3D point on object -->
  <path d="M520 20 Q 560 10 600 40 L 610 150 Q 560 160 515 140 z" fill="#30a46c" opacity=".25" stroke="#30a46c"/>
  <circle cx="530" cy="46" r="6" fill="#30a46c"/>
  <text x="430" y="40" fill="#30a46c">P = (X, Y, Z)</text>
  <line x1="530" y1="170" x2="530" y2="52" stroke="#30a46c" stroke-dasharray="3 3"/>
  <line x1="70" y1="235" x2="530" y2="235" stroke="currentColor" marker-start="url(#arr)" marker-end="url(#arr)"/>
  <text x="250" y="228" fill="currentColor">Z = độ sâu do Depth Anything V2 dự đoán (m)</text>
</svg>
"""

POINTCLOUD_MD = r"""
### Point cloud: dựng lại cảnh 3D từ một ảnh 2D

Khi chụp ảnh, camera **chiếu** mỗi điểm 3D $P=(X,Y,Z)$ xuống một pixel $(u,v)$. Phép chiếu này
làm **mất chiều sâu $Z$**. Depth Anything V2 dự đoán lại $Z$ cho từng pixel. Khi có $Z$, ta
**chiếu ngược** (back-projection) theo mô hình camera lỗ kim (pinhole):

$$X = \frac{(u - c_x)\,Z}{f_x}, \qquad Y = \frac{(v - c_y)\,Z}{f_y}, \qquad Z = Z_{\text{pred}}(u,v)$$

- $f_x, f_y$: tiêu cự tính bằng pixel. $(c_x, c_y)$: tâm ảnh. Ảnh NYU/KITTI dùng thông số **đã hiệu chuẩn**.
  Ảnh lạ thì ước lượng $f_x = \dfrac{W/2}{\tan(\text{FOV}/2)}$ từ góc nhìn ngang (FOV).
- Mỗi pixel thành một điểm 3D mang màu RGB của nó, nên toàn bộ ảnh thành một **đám mây điểm**.
- Vì sao cần **độ sâu mét** (checkpoint *Metric-Indoor/Outdoor*): độ sâu tương đối chỉ đúng
  đến một phép co giãn, nên hình 3D sẽ bị méo tỉ lệ.
- **Lọc "flying pixels"**: mạng làm mờ biên vật thể, nên pixel ở biên có $Z$ lưng chừng giữa tiền
  cảnh và hậu cảnh và "bay lơ lửng". Ta đo bước nhảy **disparity** $d = 1/Z$ trong cửa sổ 3×3:
  $\dfrac{d_{max}-d_{min}}{\operatorname{median}(d)}$. Trên mặt phẳng (sàn, tường, mặt đường), $d$ biến
  thiên tuyến tính theo $(u,v)$ nên bước nhảy nhỏ và đều. Ở biên vật thể, bước nhảy lớn, vượt ngưỡng
  thì bị loại. **Bầu trời** ($d \approx 0$, $Z \to \infty$) cũng bị loại. Cả hai tô **đỏ** ở bước ③ bên dưới.
"""

PARALLAX_SVG = """
<svg viewBox="0 0 760 300" width="100%" style="max-width:760px;color:var(--body-text-color)"
     xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="13">
  <defs>
    <marker id="arr2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
            orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker>
  </defs>
  <!-- far mountain -->
  <path d="M430 70 L520 20 L610 70 z" fill="#3e63dd" opacity=".35" stroke="#3e63dd"/>
  <text x="625" y="55" fill="#3e63dd">vật ở XA (Z lớn)</text>
  <!-- near tree -->
  <rect x="372" y="150" width="16" height="40" fill="#30a46c"/>
  <circle cx="380" cy="140" r="22" fill="#30a46c" opacity=".7"/>
  <text x="410" y="150" fill="#30a46c">vật ở GẦN (Z nhỏ)</text>
  <!-- cameras -->
  <rect x="290" y="255" width="26" height="18" rx="3" fill="#e5484d"/>
  <rect x="444" y="255" width="26" height="18" rx="3" fill="#e5484d" opacity=".55"/>
  <text x="250" y="292" fill="currentColor">C₁ (vị trí gốc)</text>
  <text x="440" y="292" fill="currentColor">C₂ (dịch t)</text>
  <line x1="318" y1="285" x2="442" y2="285" stroke="currentColor" marker-end="url(#arr2)"/>
  <text x="372" y="280" fill="currentColor">t</text>
  <!-- sight lines -->
  <line x1="303" y1="255" x2="380" y2="140" stroke="#30a46c" stroke-width="2"/>
  <line x1="457" y1="255" x2="380" y2="140" stroke="#30a46c" stroke-width="2" stroke-dasharray="6 4"/>
  <line x1="303" y1="255" x2="520" y2="35" stroke="#3e63dd" stroke-width="1.5"/>
  <line x1="457" y1="255" x2="520" y2="35" stroke="#3e63dd" stroke-width="1.5" stroke-dasharray="6 4"/>
  <!-- formula box -->
  <rect x="20" y="20" width="250" height="96" rx="8" fill="none" stroke="currentColor" opacity=".5"/>
  <text x="36" y="48" fill="currentColor" font-size="15">Δu = f · t / Z</text>
  <text x="36" y="74" fill="#30a46c">gần → góc lệch lớn → dịch nhiều</text>
  <text x="36" y="98" fill="#3e63dd">xa → góc lệch nhỏ → gần như đứng yên</text>
</svg>
"""

PARALLAX_MD = r"""
### Parallax 3D: tạo góc nhìn mới từ một ảnh tĩnh (novel view synthesis)

Khi ta dịch chuyển, vật ở **gần trôi nhanh**, vật ở **xa gần như đứng yên**. Đó là
**thị sai chuyển động** (motion parallax), một tín hiệu mà não người dùng để cảm nhận chiều sâu.
Với bản đồ độ sâu, ta mô phỏng một camera ảo di chuyển một đoạn $\mathbf{t}=(t_x,t_y,t_z)$:

1. **Chiếu ngược** mỗi pixel thành điểm 3D $P$ (giống tab Point cloud).
2. **Dời camera**: tọa độ điểm trong camera mới là $P' = P - \mathbf{t}$.
3. **Chiếu lại**: $u' = f_x X'/Z' + c_x$. Khi dịch ngang, độ dịch pixel là $\Delta u = f_x\,t_x / Z$,
   tỉ lệ nghịch với độ sâu (bước ①).
4. **Z-buffer**: khi nhiều điểm rơi vào cùng một pixel, giữ điểm **gần nhất** (vật gần che vật xa).
5. **Lỗ hổng (disocclusion)**: vùng nền trước đây bị tiền cảnh che, nay lộ ra nhưng không có dữ liệu
   (tô **hồng** ở bước ②). Vùng này được lấp bằng **inpainting** Telea (bước ③).
6. Lặp lại theo một quỹ đạo khép kín (tròn / lắc ngang / dolly tiến-lùi) và ghép thành video.

Biên độ dịch được tính theo **tỉ lệ độ sâu trung vị** của cảnh, nên cảnh trong nhà và ngoài trời
đều có chuyển động vừa phải. Biên độ càng lớn thì lỗ hổng càng lớn, và đó là giới hạn của
phương pháp dùng một ảnh.
"""

BEFORE_AFTER_MD = r"""
**Cách đọc:** kéo thanh trượt để so sánh ảnh gốc và bản đồ độ sâu. Màu **ấm** là **gần**,
màu **lạnh** là **xa**.
- *Tương đối (DAv2-Base)*: đúng là mô hình đã benchmark (NYU δ1 95.9%, AbsRel 0.058). Mô hình
  cho thứ tự gần/xa chính xác nhưng **không có đơn vị**.
- *Mét (DAv2-Metric)*: checkpoint fine-tune có đơn vị mét (trong nhà ≤ 20 m, ngoài trời ≤ 80 m).
  Có kèm thang màu và histogram.
"""
