# Gives an OLD account (made before e-mail login) an email address, so it can log in.
# Run in the campas-backend folder:   python set_email.py Maria Santos maria@example.com
import sys
import db

if len(sys.argv) != 4:
    print("Usage: python set_email.py FIRST LAST EMAIL")
    sys.exit(1)

first, last, email = sys.argv[1], sys.argv[2], sys.argv[3].strip().lower()
with db.conn() as c:
    cur = c.execute(
        "UPDATE users SET email=? WHERE lower(first_name)=lower(?) AND lower(last_name)=lower(?)",
        (email, first, last),
    )
    print("accounts updated:", cur.rowcount)
