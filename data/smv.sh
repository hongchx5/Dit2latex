
#!/usr/bin/env bash
set -euo pipefail

# ===== 模板路径，用 {?} 作为占位符 =====
PATH1="/home/user/data3/daxger9/HMER/FiT/data/style{?}"
PATH2="/home/user/data3/daxger9/HMER/pdf2img/img/0914-5k/0914-5k-style{?}"
PATH3="/home/user/data3/daxger9/HMER/pdf2img/img/0927-1w/0927-1w-style{?}"
PATH4="/home/user/data3/daxger9/HMER/pdf2img/img/1019-nest/1019-nest-style{?}"
PATH5="/home/user/data3/daxger9/HMER/pdf2img/img/crohme/crohme-style{?}"

# 预定义风格编号
xx=('1' '2' '3' '4' '5' '6' '7' '8' '10'
    '11' '12' '13' '14' '15' '16' '17' '18' '19' '20'
    '21' '22' '23' '24' '25' '26' '27' '28' '29' '30')

for v in "${xx[@]}"; do
    # 替换占位符
    p1="${PATH1//\{\?\}/${v}}"
    p2="${PATH2//\{\?\}/${v}}"
    p3="${PATH3//\{\?\}/${v}}"
    p4="${PATH4//\{\?\}/${v}}"
    p5="${PATH5//\{\?\}/${v}}"
    # 创建目标目录
    target_dir="${p1}"
    mkdir -p "${target_dir}"

    # 将来源目录中的文件复制到目标目录,把"-exec cp -f"改成“-exec mv -f”就是剪切
    for src_dir in "${p2}" "${p3}" "${p4}" "${p5}"; do
        if [[ -d "${src_dir}" ]]; then
            find "${src_dir}" -maxdepth 1 -type f -exec cp -f -t "${target_dir}" -- {} +
        else
            echo "警告: 目录不存在: ${src_dir}" >&2
        fi
    done

    echo "完成复制: style${v}"
done

echo "所有文件复制完成！"
