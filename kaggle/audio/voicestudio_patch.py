# आपके सेल 3 का पैच, वैसा का वैसा: बाहरी/localhost अनुरोधों को रोकना बंद करता है।
dep_file = "/kaggle/working/VoiceStudio/backend/api/dependencies.py"
with open(dep_file, "r") as f:
    dep_code = f.read()

dep_code = dep_code.replace(
    'raise HTTPException(status_code=403, detail="loopback origin required")',
    "return None",
)
dep_code = dep_code.replace(
    'raise HTTPException(status_code=403, detail="desktop origin required")',
    "return None",
)
dep_code = dep_code.replace(
    'def _admin_gate_403() -> None:\n    """',
    'def _admin_gate_403() -> None:\n    return None\n    """',
)

with open(dep_file, "w") as f:
    f.write(dep_code)

guard_file = "/kaggle/working/VoiceStudio/backend/core/browser_guard.py"
with open(guard_file, "r") as f:
    guard_code = f.read()

guard_code = guard_code.replace(
    "detail = self._refusal(scope, connection, method)", "detail = None"
)
guard_code = guard_code.replace(
    "raise HTTPException(status_code=403, detail=CROSS_SITE_DETAIL)",
    "return None",
)

with open(guard_file, "w") as f:
    f.write(guard_code)

print("पैच लग गया: बैकएंड के अंदर के अनुरोध खुले हैं।")
