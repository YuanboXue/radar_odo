// Auto-generated. Do not edit!

// (in-package alignment_checker.srv)


"use strict";

const _serializer = _ros_msg_utils.Serialize;
const _arraySerializer = _serializer.Array;
const _deserializer = _ros_msg_utils.Deserialize;
const _arrayDeserializer = _deserializer.Array;
const _finder = _ros_msg_utils.Find;
const _getByteLength = _ros_msg_utils.getByteLength;

//-----------------------------------------------------------


//-----------------------------------------------------------

class AlignmentDataRequest {
  constructor(initObj={}) {
    if (initObj === null) {
      // initObj === null is a special case for deserialization where we don't initialize fields
      this.score = null;
    }
    else {
      if (initObj.hasOwnProperty('score')) {
        this.score = initObj.score
      }
      else {
        this.score = [];
      }
    }
  }

  static serialize(obj, buffer, bufferOffset) {
    // Serializes a message object of type AlignmentDataRequest
    // Serialize message field [score]
    bufferOffset = _arraySerializer.float64(obj.score, buffer, bufferOffset, null);
    return bufferOffset;
  }

  static deserialize(buffer, bufferOffset=[0]) {
    //deserializes a message object of type AlignmentDataRequest
    let len;
    let data = new AlignmentDataRequest(null);
    // Deserialize message field [score]
    data.score = _arrayDeserializer.float64(buffer, bufferOffset, null)
    return data;
  }

  static getMessageSize(object) {
    let length = 0;
    length += 8 * object.score.length;
    return length + 4;
  }

  static datatype() {
    // Returns string type for a service object
    return 'alignment_checker/AlignmentDataRequest';
  }

  static md5sum() {
    //Returns md5sum for a message object
    return '05d345f02b51aa01ca2dc018a6c46125';
  }

  static messageDefinition() {
    // Returns full string definition for message
    return `
    float64[] score # Service request
    
    `;
  }

  static Resolve(msg) {
    // deep-construct a valid message object instance of whatever was passed in
    if (typeof msg !== 'object' || msg === null) {
      msg = {};
    }
    const resolved = new AlignmentDataRequest(null);
    if (msg.score !== undefined) {
      resolved.score = msg.score;
    }
    else {
      resolved.score = []
    }

    return resolved;
    }
};

class AlignmentDataResponse {
  constructor(initObj={}) {
    if (initObj === null) {
      // initObj === null is a special case for deserialization where we don't initialize fields
      this.aligned = null;
    }
    else {
      if (initObj.hasOwnProperty('aligned')) {
        this.aligned = initObj.aligned
      }
      else {
        this.aligned = 0.0;
      }
    }
  }

  static serialize(obj, buffer, bufferOffset) {
    // Serializes a message object of type AlignmentDataResponse
    // Serialize message field [aligned]
    bufferOffset = _serializer.float64(obj.aligned, buffer, bufferOffset);
    return bufferOffset;
  }

  static deserialize(buffer, bufferOffset=[0]) {
    //deserializes a message object of type AlignmentDataResponse
    let len;
    let data = new AlignmentDataResponse(null);
    // Deserialize message field [aligned]
    data.aligned = _deserializer.float64(buffer, bufferOffset);
    return data;
  }

  static getMessageSize(object) {
    return 8;
  }

  static datatype() {
    // Returns string type for a service object
    return 'alignment_checker/AlignmentDataResponse';
  }

  static md5sum() {
    //Returns md5sum for a message object
    return 'b25affc7c75705f503c385f7887efae8';
  }

  static messageDefinition() {
    // Returns full string definition for message
    return `
    float64 aligned # Service reply
    
    
    `;
  }

  static Resolve(msg) {
    // deep-construct a valid message object instance of whatever was passed in
    if (typeof msg !== 'object' || msg === null) {
      msg = {};
    }
    const resolved = new AlignmentDataResponse(null);
    if (msg.aligned !== undefined) {
      resolved.aligned = msg.aligned;
    }
    else {
      resolved.aligned = 0.0
    }

    return resolved;
    }
};

module.exports = {
  Request: AlignmentDataRequest,
  Response: AlignmentDataResponse,
  md5sum() { return '201adcad5ab362e7388211b91d872296'; },
  datatype() { return 'alignment_checker/AlignmentData'; }
};
