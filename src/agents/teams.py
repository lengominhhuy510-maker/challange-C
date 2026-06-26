"""
Team configurations — 6 môn × 1 cỗ máy team theo vai trò (§2.2 & §3.1 của idea_c.md).

Triết lý: mỗi môn chỉ là một CẤU HÌNH của cùng một pipeline (claim → 2 solver
song song → synthesis/reflect), không phải một con bot tách rời. Toàn bộ
khác biệt giữa các team nằm gọn trong :class:`TeamConfig` — hệ thống sẽ tra
cứu config theo tag môn rồi dùng chung một bộ code (orchestrator + solver +
synthesis) để chạy.

Khác biệt giữa 6 team chỉ ở 3 trường:
  - ``system_prompt_suffix``: phần thêm vào prompt solver để chuyên biệt hoá
    theo môn (nhấn mạnh công thức thường gặp, lỗi hay mắc, cách trình bày).
  - ``few_shot_examples``: ví dụ mẫu cho solver (mặc định rỗng; bổ sung khi
    cần nâng chất lượng theo từng môn).
  - ``retrieval_filter``: filter metadata khi truy hồi RAG theo môn
    (``None`` cho team liên môn ``others`` — không lọc, lấy toàn cục).

File này CHỈ giữ cấu hình — KHÔNG chứa AG2 run logic (logic chạy team nằm ở
``orchestrator.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Subjects — 5 môn chuẩn + 1 team `others` cho câu lệch phạm vi (§2.2)
# ---------------------------------------------------------------------------
SUBJECTS: list[str] = ["toán", "lý", "hóa", "văn", "anh", "others"]


@dataclass
class TeamConfig:
    """Cấu hình team cho 1 môn — cùng code, khác prompt/scope retrieval.

    Attributes:
        subject: Tag môn (``"toán" | "lý" | "hóa" | "văn" | "anh" | "others"``).
        system_prompt_suffix: Chuỗi bổ sung vào prompt solver, chuyên biệt hoá
            theo môn. CoT framework theo dạng câu đã có ở
            ``cot_templates.py``; suffix này nhấn mạnh môn-cụ-thể.
        few_shot_examples: Danh sách ví dụ mẫu (mỗi phần tử là ``dict`` với
            các khoá tuỳ ý như ``question``/``options``/``answer``/``reasoning``).
            Để trống nếu chưa có dữ liệu curated.
        retrieval_filter: Biểu thức filter metadata khi truy hồi RAG theo
            môn, ví dụ ``"subject=toán"``. ``None`` = không lọc (lấy toàn cục),
            dùng cho team ``others``.
    """

    subject: str
    system_prompt_suffix: str
    few_shot_examples: list[dict] = field(default_factory=list)
    retrieval_filter: str | None = None


# ---------------------------------------------------------------------------
# System-prompt suffix per subject (§2.2 + §3.3 + §0.5.3)
# ---------------------------------------------------------------------------
# Mỗi suffix chuyên biệt hoá solver cho môn tương ứng. CoT framework theo dạng
# câu (cấu trúc bước bắt buộc) đã có ở ``cot_templates.py``; suffix dưới đây
# bổ sung nhấn mạnh theo môn — công thức thường gặp, lỗi hay mắc, cách trình
# bày, và gợi ý tận dụng ngữ cảnh RAG khi có.

_TOAN_SUFFIX = (
    "Bạn đang giải một câu trắc nghiệm TOÁN. Chuyên về tính toán chính xác.\n"
    "- LUÔN liệt kê dữ kiện đã cho và xác định đại lượng cần tìm trước khi tính.\n"
    "- Ưu tiên công thức / định lý cổ điển; ghi rõ tên và dạng công thức dùng.\n"
    "- Thế số từng bước, kiểm tra đơn vị + sanity check độ lớn kết quả.\n"
    "- Tuyệt đối không bỏ bước; mỗi biến đổi phải có căn cứ.\n"
    "- Với câu đại số: rút gọn trước khi thay số. Với câu hình: ghi ký hiệu điểm "
    "và quan hệ trước khi tính độ dài / góc."
)

_LY_SUFFIX = (
    "Bạn đang giải một câu trắc nghiệm VẬT LÝ. Chuyên về mô hình hoá hiện tượng.\n"
    "- Xác định hiện tượng vật lý, hệ quy chiếu và các đại lượng đặc trưng.\n"
    "- Áp dụng định luật bảo toàn (năng lượng, động lượng, điện tích) hoặc công "
    "thức đặc thù (Newton, Coulomb, Faraday,...) — ghi rõ tên định luật.\n"
    "- Kiểm tra đơn vị SI + ước lượng độ lớn (đặc biệt với bài điện / dao động "
    " / sóng).\n"
    "- Với bài thí nghiệm: chú ý sai số, điều kiện lý tưởng, và quy ước chiều "
    "dòng điện / lực."
)

_HOA_SUFFIX = (
    "Bạn đang giải một câu trắc nghiệm HÓA HỌC. Chuyên về phản ứng và tính chất.\n"
    "- Xác định loại phản ứng (axit-bazơ, oxi hoá-khử, este, polymer,...) và cân "
    "bằng nếu cần.\n"
    "- Ưu tiên công thức cấu tạo, số oxi hoá, bảng tuần hoàn, pH / hằng số cân "
    "bằng.\n"
    "- Đọc kỹ đề về trạng thái (r / l / khí), nồng độ, nhiệt độ — chúng quyết "
    "định sản phẩm và chiều phản ứng.\n"
    "- Tính theo mol là chuẩn; xác định chất dư / chất hạn chế trước khi suy ra "
    "lượng sản phẩm."
)

_VAN_SUFFIX = (
    "Bạn đang giải một câu trắc nghiệm NGỮ VĂN. Chuyên về đọc hiểu và phân tích "
    "văn bản.\n"
    "- Tóm ý chính đoạn văn / ngữ liệu trước khi xét từng đáp án.\n"
    "- Xác định yêu cầu đề (nội dung, nghệ thuật, ý nghĩa,...) rồi tìm bằng "
    "chứng trong văn bản — dẫn nguyên văn khi cần.\n"
    "- Ưu tiên từ ngữ khoá, hình ảnh, biện pháp tu từ làm căn cứ.\n"
    "- Tuyệt đối không suy đoán ngoài đề; chỉ chọn đáp án có căn cứ trong văn "
    "bản hoặc kiến thức chuẩn của chương trình."
)

_ANH_SUFFIX = (
    "Bạn đang giải một câu trắc nghiệm TIẾNG ANH. Chuyên về ngữ pháp và từ vựng.\n"
    "- Xác định điểm cần kiểm: thì, mạo từ, giới từ, loại từ, từ vựng, ngữ "
    "nghĩa, hay kỹ năng (đọc / nghe) theo yêu cầu đề.\n"
    "- Thử từng đáp án vào chỗ trống / ngữ cảnh; loại đáp án sai về collocation "
    "hoặc vi phạm quy tắc ngữ pháp.\n"
    "- Chú ý cấu trúc câu (mệnh đề quan hệ, câu điều kiện, bị động,...) và dấu "
    "hiệu nhận biết (yet / already / just / for / since / ...).\n"
    "- Với câu từ vựng: cân nhắc nghĩa gốc + nghĩa theo ngữ cảnh; tránh bẫy "
    "các từ gần nghĩa nhau."
)

_OTHERS_SUFFIX = (
    "Bạn đang giải một câu hỏi LIÊN MÔN / KIẾN THỨC TỔNG HỢP. Chuyên về suy "
    "luận đa lĩnh vực.\n"
    "- Phân rã câu hỏi thành các sub-claim (yêu cầu nhỏ) trước khi xét đáp án.\n"
    "- Với mỗi sub-claim, ưu tiên dùng ngữ cảnh truy hồi (RAG) nếu có; nếu "
    "không có thì dùng tri thức nền và ghi rõ căn cứ.\n"
    "- Tổng hợp kết quả từng sub-claim; kiểm tra tính nhất quán giữa các phần.\n"
    "- Loại đáp án thiếu căn cứ hoặc mâu thuẫn với bất kỳ sub-claim nào."
)


# ---------------------------------------------------------------------------
# TEAM_CONFIGS — 6 cấu hình (mỗi môn 1 team)
# ---------------------------------------------------------------------------

TEAM_CONFIGS: dict[str, TeamConfig] = {
    "toán": TeamConfig(
        subject="toán",
        system_prompt_suffix=_TOAN_SUFFIX,
        few_shot_examples=[],
        retrieval_filter="subject=toán",
    ),
    "lý": TeamConfig(
        subject="lý",
        system_prompt_suffix=_LY_SUFFIX,
        few_shot_examples=[],
        retrieval_filter="subject=lý",
    ),
    "hóa": TeamConfig(
        subject="hóa",
        system_prompt_suffix=_HOA_SUFFIX,
        few_shot_examples=[],
        retrieval_filter="subject=hóa",
    ),
    "văn": TeamConfig(
        subject="văn",
        system_prompt_suffix=_VAN_SUFFIX,
        few_shot_examples=[],
        retrieval_filter="subject=văn",
    ),
    "anh": TeamConfig(
        subject="anh",
        system_prompt_suffix=_ANH_SUFFIX,
        few_shot_examples=[],
        retrieval_filter="subject=anh",
    ),
    "others": TeamConfig(
        subject="others",
        system_prompt_suffix=_OTHERS_SUFFIX,
        few_shot_examples=[],
        retrieval_filter=None,
    ),
}


def pick_team(subject: str) -> TeamConfig:
    """Tra cứu :class:`TeamConfig` theo tag môn; chuẩn hoá tag lạ về ``others``.

    Đây là helper thuần (chỉ dict lookup, không tạo agent, không gọi AG2) —
    orchestrator sẽ gọi hàm này để lấy cấu hình rồi tự chạy pipeline.

    Args:
        subject: Tag môn do Claim Agent sinh ra (xem
            :class:`~src.config.ClaimOutput`). Có thể là một trong
            ``SUBJECTS``; giá trị ngoài tập này sẽ được coi là
            ``"others"`` (câu lệch phạm vi / liên môn).

    Returns:
        :class:`TeamConfig` tương ứng. Tag hợp lệ trả về đúng team đó; tag
        lạ / rỗng / ``None`` trả về team ``others``.
    """
    if subject and subject in TEAM_CONFIGS:
        return TEAM_CONFIGS[subject]
    return TEAM_CONFIGS["others"]
