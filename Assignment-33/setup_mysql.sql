-- setup_mysql.sql - creates the MySQL database for Part 3.
--
-- HOW TO RUN IT IN MYSQL WORKBENCH
--   1. Open MySQL Workbench and open (or create) a connection to your local MySQL server (usually localhost:3306, user root).
--   2. File > Open SQL Script... > choose this file   (or paste the content into a new query tab).
--   3. Click the lightning bolt "Execute" button (Ctrl+Shift+Enter) to run the whole script.
--   4. In the left "Schemas" panel click the refresh icon: the schema  company_db  with the tables  departments  and  projects  appears.
--
-- The Python script  PART3_MySQL_Workbench/part3_task1_create_mysql_database.py  creates exactly the same thing from code.
-- Safe to run again: the tables are emptied and refilled.

CREATE DATABASE IF NOT EXISTS company_db CHARACTER SET utf8mb4;
USE company_db;

CREATE TABLE IF NOT EXISTS departments (
    dept_id INT PRIMARY KEY,
    name VARCHAR(50),
    location VARCHAR(50),
    annual_budget INT,
    head_of_department VARCHAR(50)
);

CREATE TABLE IF NOT EXISTS projects (
    project_id INT PRIMARY KEY,
    project_name VARCHAR(100),
    department VARCHAR(50),
    budget INT,
    status VARCHAR(20)
);

DELETE FROM projects;
DELETE FROM departments;

INSERT INTO departments (dept_id, name, location, annual_budget, head_of_department) VALUES
    (1, 'Engineering', 'Bengaluru', 5000000, 'Carol Davis'),
    (2, 'Sales', 'Mumbai', 3000000, 'Eva Brown'),
    (3, 'HR', 'Pune', 1200000, 'Henry Clark'),
    (4, 'Marketing', 'Delhi', 2500000, 'Irene Walker'),
    (5, 'Finance', 'Mumbai', 1800000, 'Leo Young');

INSERT INTO projects (project_id, project_name, department, budget, status) VALUES
    (1, 'Mobile App Rebuild', 'Engineering', 900000, 'In Progress'),
    (2, 'Cloud Migration', 'Engineering', 1500000, 'In Progress'),
    (3, 'Data Platform', 'Engineering', 1100000, 'Planned'),
    (4, 'Regional Expansion', 'Sales', 700000, 'In Progress'),
    (5, 'CRM Upgrade', 'Sales', 400000, 'Completed'),
    (6, 'Hiring Drive 2025', 'HR', 250000, 'Completed'),
    (7, 'Employee Wellness', 'HR', 150000, 'Planned'),
    (8, 'Brand Relaunch', 'Marketing', 800000, 'In Progress'),
    (9, 'Annual Audit', 'Finance', 300000, 'Completed'),
    (10, 'Budget Automation', 'Finance', 450000, 'Planned');

-- check
SELECT * FROM departments;
SELECT * FROM projects;
