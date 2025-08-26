from flask import Blueprint, render_template, request, redirect, url_for, session
import sqlite3

auth = Blueprint('auth', __name__)

# SQLite database connection
def get_db_connection():
    conn = sqlite3.connect('database/app.db')
    conn.row_factory = sqlite3.Row  # Allows column access by name
    return conn

# Signup route
@auth.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['email']
        password = request.form['password']
        
        # Connect to the database and check if the user already exists
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM users WHERE username = ?', (username,))
        user = cursor.fetchone()
        
        if user:
            return "User already exists, please choose a different email"
        
        # Insert new user into the database
        cursor.execute('INSERT INTO users (username, password) VALUES (?, ?)', (username, password))
        conn.commit()
        conn.close()

        # After signing up, store the username in the session and redirect
        session['user'] = username
        return redirect('/')
    
    return render_template('signup.html')

# Login route
@auth.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['email']
        password = request.form['password']
        
        # Connect to the database and check if the credentials are correct
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM users WHERE username = ? AND password = ?', (username, password))
        user = cursor.fetchone()
        conn.close()

        if user:
            # Store user in session and redirect to home page
            session['user'] = user['username']
            return redirect('/')
        else:
            return "Invalid username or password"
    
    return render_template('login.html')

# Logout route
@auth.route('/logout')
def logout():
    # Clear the session to log the user out
    session.pop('user', None)
    return redirect('/login')
