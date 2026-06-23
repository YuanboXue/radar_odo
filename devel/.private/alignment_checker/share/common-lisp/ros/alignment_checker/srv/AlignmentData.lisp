; Auto-generated. Do not edit!


(cl:in-package alignment_checker-srv)


;//! \htmlinclude AlignmentData-request.msg.html

(cl:defclass <AlignmentData-request> (roslisp-msg-protocol:ros-message)
  ((score
    :reader score
    :initarg :score
    :type (cl:vector cl:float)
   :initform (cl:make-array 0 :element-type 'cl:float :initial-element 0.0)))
)

(cl:defclass AlignmentData-request (<AlignmentData-request>)
  ())

(cl:defmethod cl:initialize-instance :after ((m <AlignmentData-request>) cl:&rest args)
  (cl:declare (cl:ignorable args))
  (cl:unless (cl:typep m 'AlignmentData-request)
    (roslisp-msg-protocol:msg-deprecation-warning "using old message class name alignment_checker-srv:<AlignmentData-request> is deprecated: use alignment_checker-srv:AlignmentData-request instead.")))

(cl:ensure-generic-function 'score-val :lambda-list '(m))
(cl:defmethod score-val ((m <AlignmentData-request>))
  (roslisp-msg-protocol:msg-deprecation-warning "Using old-style slot reader alignment_checker-srv:score-val is deprecated.  Use alignment_checker-srv:score instead.")
  (score m))
(cl:defmethod roslisp-msg-protocol:serialize ((msg <AlignmentData-request>) ostream)
  "Serializes a message object of type '<AlignmentData-request>"
  (cl:let ((__ros_arr_len (cl:length (cl:slot-value msg 'score))))
    (cl:write-byte (cl:ldb (cl:byte 8 0) __ros_arr_len) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 8) __ros_arr_len) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 16) __ros_arr_len) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 24) __ros_arr_len) ostream))
  (cl:map cl:nil #'(cl:lambda (ele) (cl:let ((bits (roslisp-utils:encode-double-float-bits ele)))
    (cl:write-byte (cl:ldb (cl:byte 8 0) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 8) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 16) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 24) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 32) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 40) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 48) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 56) bits) ostream)))
   (cl:slot-value msg 'score))
)
(cl:defmethod roslisp-msg-protocol:deserialize ((msg <AlignmentData-request>) istream)
  "Deserializes a message object of type '<AlignmentData-request>"
  (cl:let ((__ros_arr_len 0))
    (cl:setf (cl:ldb (cl:byte 8 0) __ros_arr_len) (cl:read-byte istream))
    (cl:setf (cl:ldb (cl:byte 8 8) __ros_arr_len) (cl:read-byte istream))
    (cl:setf (cl:ldb (cl:byte 8 16) __ros_arr_len) (cl:read-byte istream))
    (cl:setf (cl:ldb (cl:byte 8 24) __ros_arr_len) (cl:read-byte istream))
  (cl:setf (cl:slot-value msg 'score) (cl:make-array __ros_arr_len))
  (cl:let ((vals (cl:slot-value msg 'score)))
    (cl:dotimes (i __ros_arr_len)
    (cl:let ((bits 0))
      (cl:setf (cl:ldb (cl:byte 8 0) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 8) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 16) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 24) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 32) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 40) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 48) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 56) bits) (cl:read-byte istream))
    (cl:setf (cl:aref vals i) (roslisp-utils:decode-double-float-bits bits))))))
  msg
)
(cl:defmethod roslisp-msg-protocol:ros-datatype ((msg (cl:eql '<AlignmentData-request>)))
  "Returns string type for a service object of type '<AlignmentData-request>"
  "alignment_checker/AlignmentDataRequest")
(cl:defmethod roslisp-msg-protocol:ros-datatype ((msg (cl:eql 'AlignmentData-request)))
  "Returns string type for a service object of type 'AlignmentData-request"
  "alignment_checker/AlignmentDataRequest")
(cl:defmethod roslisp-msg-protocol:md5sum ((type (cl:eql '<AlignmentData-request>)))
  "Returns md5sum for a message object of type '<AlignmentData-request>"
  "201adcad5ab362e7388211b91d872296")
(cl:defmethod roslisp-msg-protocol:md5sum ((type (cl:eql 'AlignmentData-request)))
  "Returns md5sum for a message object of type 'AlignmentData-request"
  "201adcad5ab362e7388211b91d872296")
(cl:defmethod roslisp-msg-protocol:message-definition ((type (cl:eql '<AlignmentData-request>)))
  "Returns full string definition for message of type '<AlignmentData-request>"
  (cl:format cl:nil "float64[] score # Service request~%~%~%"))
(cl:defmethod roslisp-msg-protocol:message-definition ((type (cl:eql 'AlignmentData-request)))
  "Returns full string definition for message of type 'AlignmentData-request"
  (cl:format cl:nil "float64[] score # Service request~%~%~%"))
(cl:defmethod roslisp-msg-protocol:serialization-length ((msg <AlignmentData-request>))
  (cl:+ 0
     4 (cl:reduce #'cl:+ (cl:slot-value msg 'score) :key #'(cl:lambda (ele) (cl:declare (cl:ignorable ele)) (cl:+ 8)))
))
(cl:defmethod roslisp-msg-protocol:ros-message-to-list ((msg <AlignmentData-request>))
  "Converts a ROS message object to a list"
  (cl:list 'AlignmentData-request
    (cl:cons ':score (score msg))
))
;//! \htmlinclude AlignmentData-response.msg.html

(cl:defclass <AlignmentData-response> (roslisp-msg-protocol:ros-message)
  ((aligned
    :reader aligned
    :initarg :aligned
    :type cl:float
    :initform 0.0))
)

(cl:defclass AlignmentData-response (<AlignmentData-response>)
  ())

(cl:defmethod cl:initialize-instance :after ((m <AlignmentData-response>) cl:&rest args)
  (cl:declare (cl:ignorable args))
  (cl:unless (cl:typep m 'AlignmentData-response)
    (roslisp-msg-protocol:msg-deprecation-warning "using old message class name alignment_checker-srv:<AlignmentData-response> is deprecated: use alignment_checker-srv:AlignmentData-response instead.")))

(cl:ensure-generic-function 'aligned-val :lambda-list '(m))
(cl:defmethod aligned-val ((m <AlignmentData-response>))
  (roslisp-msg-protocol:msg-deprecation-warning "Using old-style slot reader alignment_checker-srv:aligned-val is deprecated.  Use alignment_checker-srv:aligned instead.")
  (aligned m))
(cl:defmethod roslisp-msg-protocol:serialize ((msg <AlignmentData-response>) ostream)
  "Serializes a message object of type '<AlignmentData-response>"
  (cl:let ((bits (roslisp-utils:encode-double-float-bits (cl:slot-value msg 'aligned))))
    (cl:write-byte (cl:ldb (cl:byte 8 0) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 8) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 16) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 24) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 32) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 40) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 48) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 56) bits) ostream))
)
(cl:defmethod roslisp-msg-protocol:deserialize ((msg <AlignmentData-response>) istream)
  "Deserializes a message object of type '<AlignmentData-response>"
    (cl:let ((bits 0))
      (cl:setf (cl:ldb (cl:byte 8 0) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 8) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 16) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 24) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 32) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 40) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 48) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 56) bits) (cl:read-byte istream))
    (cl:setf (cl:slot-value msg 'aligned) (roslisp-utils:decode-double-float-bits bits)))
  msg
)
(cl:defmethod roslisp-msg-protocol:ros-datatype ((msg (cl:eql '<AlignmentData-response>)))
  "Returns string type for a service object of type '<AlignmentData-response>"
  "alignment_checker/AlignmentDataResponse")
(cl:defmethod roslisp-msg-protocol:ros-datatype ((msg (cl:eql 'AlignmentData-response)))
  "Returns string type for a service object of type 'AlignmentData-response"
  "alignment_checker/AlignmentDataResponse")
(cl:defmethod roslisp-msg-protocol:md5sum ((type (cl:eql '<AlignmentData-response>)))
  "Returns md5sum for a message object of type '<AlignmentData-response>"
  "201adcad5ab362e7388211b91d872296")
(cl:defmethod roslisp-msg-protocol:md5sum ((type (cl:eql 'AlignmentData-response)))
  "Returns md5sum for a message object of type 'AlignmentData-response"
  "201adcad5ab362e7388211b91d872296")
(cl:defmethod roslisp-msg-protocol:message-definition ((type (cl:eql '<AlignmentData-response>)))
  "Returns full string definition for message of type '<AlignmentData-response>"
  (cl:format cl:nil "float64 aligned # Service reply~%~%~%~%"))
(cl:defmethod roslisp-msg-protocol:message-definition ((type (cl:eql 'AlignmentData-response)))
  "Returns full string definition for message of type 'AlignmentData-response"
  (cl:format cl:nil "float64 aligned # Service reply~%~%~%~%"))
(cl:defmethod roslisp-msg-protocol:serialization-length ((msg <AlignmentData-response>))
  (cl:+ 0
     8
))
(cl:defmethod roslisp-msg-protocol:ros-message-to-list ((msg <AlignmentData-response>))
  "Converts a ROS message object to a list"
  (cl:list 'AlignmentData-response
    (cl:cons ':aligned (aligned msg))
))
(cl:defmethod roslisp-msg-protocol:service-request-type ((msg (cl:eql 'AlignmentData)))
  'AlignmentData-request)
(cl:defmethod roslisp-msg-protocol:service-response-type ((msg (cl:eql 'AlignmentData)))
  'AlignmentData-response)
(cl:defmethod roslisp-msg-protocol:ros-datatype ((msg (cl:eql 'AlignmentData)))
  "Returns string type for a service object of type '<AlignmentData>"
  "alignment_checker/AlignmentData")